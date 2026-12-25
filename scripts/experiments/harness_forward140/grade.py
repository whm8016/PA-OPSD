"""All requests go through the pinned official Content function, with a shared call ledger."""
from .common import *
from ..dk_teacher128.grade import execute,budget,last,deck
from collections import Counter
import sys,time,random

def historical(sc,refs):
    ref={r['_key']:sc._norm_text(r['content']) for r in refs}
    props=dict(commit=deck.UPSTREAM,sha=deck.GRADER,helper=deck.HELPER,gold=deck.REFERENCE,
               model=deck.MODEL,url=deck.GATEWAY,temperature=0,max_tokens=2500)
    cache={};fingerprints={}
    expected=rows(CTRL/'generate/responses.jsonl')
    for path in [BASELINE/'results.jsonl',*sorted((BASELINE.parent/'nightGrade01').glob('*.results.jsonl'))]:
        cfg=read(path.parent/'config.json')
        assert all(cfg[k]==v for k,v in props.items())
        data=rows(path);assert len(data)==140 and {t['id'] for t in data}==set(ref)
        for j in data:
            r=j['result']
            if not r or not r.get('scores'):continue
            assert r['key']==j['key']==deck.bind(sc,j['pred'],j['gold'])
            assert j['gold']==ref[j['id']]
            if path.parent==BASELINE:
                assert j['pred']==sc._norm_text(next(x['content'] for x in expected if x['id']==j['id']))
            if j['key'] not in cache:cache[j['key']]=(r,str(path))
        fingerprints[str(path)]=sha(path)
    assert len(cache)>=140
    return cache,fingerprints,ref

def run(out,blocks,cap,retries):
    calls=out/'calls';stream=ROOT/'stream01'
    dump(out/'plan.json',dict(api_cap=cap,retries=retries,entry=sha(Path(__file__)),stream=str(stream),
        seed=42,provider=deck.GATEWAY,model=deck.MODEL,scope='official Content only',blocks=blocks))
    def feeds(sc,refs):
        cache,sources,ref=historical(sc,refs)
        dump(out/'reuse.json',sources)
        print('existing unique',len(cache),flush=True)
        for idx in blocks:
            end=time.time()+7200
            ready=stream/f'ready{idx:02}.json'
            while not ready.exists():
                if (stream/'exit.txt').exists() or time.time()>end:raise RuntimeError('stream interrupted')
                time.sleep(10)
            src=stream/f'block{idx:02}.jsonl'
            assert sha(src)==read(ready)['sha']
            docs=rows(src)
            assert len(docs)==20
            jobs=[];unique={}
            for d in docs:
                a=sc._norm_text(d['content']);b=ref[d['id']]
                task=dict(slot=f"{d['arm']}_{d['i']:03d}",id=d['id'],arm=d['arm'],i=d['i'],pred=a,gold=b,key=deck.bind(sc,a,b))
                jobs.append(task);key=task['key']
                if not key:
                    assert not a
                    continue
                if key not in cache:unique.setdefault(key,task)
            save(out/f'jobs{idx:02}.jsonl',jobs)
            todo=list(unique.values())
            random.Random(42+idx).shuffle(todo)
            yield f'pair{idx:02}',todo
            values=[]
            for j in jobs:
                k=j['key']
                if not k:
                    scores,reason,error=sc._grade_content_with_gpt(sc.GradeConfig(deck.MODEL,0,2500,1,False),j['pred'],j['gold'])
                    r=dict(key=k,slot=j['slot'],scores=scores,reason=reason,error=error);source='official_empty'
                elif k in cache:
                    r,source=cache[k]
                else:
                    origin=unique[k]
                    r=last(origin,calls)
                    assert not r or r['key']==k
                    source='calls/'+origin['slot']
                    if r.get('scores'):cache[k]=(r,source)
                values.append(dict(**j,via=source,result=r,reused=not source=='calls/'+j['slot']))
            save(out/f'scores{idx:02}.jsonl',values)
            print('complete',idx,len(todo),len(values),sum(bool(w['result'].get('scores')) for w in values),flush=True)
    execute(out,cap,retries,feeds)
    usage=Counter()
    for f in calls.glob('*.json'):
        z=read(f)
        assert z['model']==deck.MODEL
        usage.update({k:v for k,v in (z.get('usage') or {}).items() if type(v)==int})
    allrows=[z for i in blocks for z in rows(out/f'scores{i:02}.jsonl')]
    save(out/'all.jsonl',allrows)
    dump(out/'status.json',dict(valid=sum(bool(z['result'].get('scores')) for z in allrows),n=len(allrows),
        requested=budget(calls)[0],retries=budget(calls)[1],reused=sum(z['reused'] for z in allrows),usage=usage))
if __name__=='__main__':run(Path(sys.argv[1]),list(range(14)),320,40)
