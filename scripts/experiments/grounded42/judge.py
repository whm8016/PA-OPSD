"""BUPT official Content subtask, full replay and one cumulative ledger."""
import sys, time, random, collections, threading, msvcrt
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from . import R,J,read,rows,sha,lines,load,dump,hidden,EXTENDED,header,qid
from ..dk_teacher128 import grade as engine
from ..dk_teacher128.compare import ledger
from ..dk_joint42 import analysis as original
from ..opd_evolution_research import content_deck as deck
from ..tutor_loss20.grade import CFG,arrange,replay
from .verify import verify

T=R/'revision'
D=R/'content';C=D/'calls'
CAP=872
RETRY=32

def config():
    assert read(R/'plan.json')['total_cap']==1000 and CAP+len(list(T.glob('*.claim')))==1000
    assert read(R/'targets/clean.json')['prompts']==sha(T/'jobs.json')
    assert deck.UPSTREAM=='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
    assert deck.MODEL=='deepseek-v4-flash' and deck.GATEWAY=='https://myai.bupt.edu.cn/llm-gw/v1'
    D.mkdir(exist_ok=True)
    if (D/'config.json').exists():assert read(D/'config.json')==dict(**CFG,authorized=CAP,extra_cap=RETRY)

def job(arm):
    assert arm in EXTENDED
    jobs=[p for p in R.glob(arm+'_fit[0-9][0-9]') if (p/'verified.json').exists()]
    assert len(jobs)==1,(arm,jobs)
    return jobs[0]

def baseline():
    by,info=original.validate()
    p=J/'final02/responses.jsonl'
    assert sha(p)==read(J/'final02/paired.json')['files']['responses']
    old=rows(p); tagged=original.tagged()
    sc,refs=deck.source()
    byid={r['_key']:sc._norm_text(r['content']) for r in refs}
    cache=[]
    for k in ('start','a','b'):
        for i,(x,v,s) in enumerate(zip(tagged[k],old,by[k],strict=True)):
            assert x['id']==v['id'] and x['content']==v[k]['content'] and s['scores']==v[k]['scores']
            key=deck.bind(sc,sc._norm_text(x['content']),byid[x['id']])
            cache.append(dict(id=x['id'],key=key,source=p.as_posix(),sha=sha(p),k=k,i=i,scores=s['scores']))
    assert len(cache)==420
    out=D/'baseline.jsonl'
    if not out.exists():lines(out,cache)
    assert rows(out)==cache
    note=dict(upstream=CFG,sha=sha(out),old=info,used_api=0,revision=ledger(T))
    if not (D/'replay.json').exists():dump(D/'replay.json',note)
    assert read(D/'replay.json')==note
    print('verified',len(cache),info['replayed_valid'],note['revision'])

def cache(sc,ref,arms):
    base=D/'baseline.jsonl'
    assert sha(base)==read(D/'replay.json')['sha']
    archive={}
    for v in rows(base):
        assert sha(v['source'])==v['sha']
        archive.setdefault((v['id'],v['key']),v)
    lookup={}
    for name in ('dk_teacher128_20261220_r1','tutor_loss20_20261220_r1','paper21_20261220_r1',R.name):
        folder=R.parent/name/'content'
        if not (folder/'config.json').exists():
            assert name==R.name;continue
        c=read(folder/'config.json')
        assert all(c[key]==value for key,value in CFG.items())
        for path in sorted(folder.glob('*.jsonl')):
            if path.name=='baseline.jsonl' or (folder==D and path.stem in arms):continue
            jobs=rows(path)
            if not jobs or 'slot' not in jobs[0]:continue
            assert len(jobs)==140
            for j in jobs:
                if (j['id'],j['key']) in archive:continue
                lookup.setdefault((j['id'],j['key']),[]).append((folder/'calls',j))
    return archive,lookup

def tasks(arm,sc,refs):
    location=job(arm)
    v=verify(location)
    assert v['arm']==arm and v['n']==140 and v['steps']==32 and not v['smoke'] and v['first_replayed']
    return engine.bind(arm,sc,refs,job=location,directory=D,loader=load)

def check_budget():
    n,r=engine.budget(C)
    assert n<=CAP and r<=RETRY
    assert len(list(T.glob('*.claim')))+n<=1000
    assert sorted(read(x)['seq'] for x in C.glob('*.claim'))==list(range(1,n+1))
    return n,r

class QuietPool(ThreadPoolExecutor):
    """Check provider failures after small blocks. Never change the official parser."""
    def __init__(self,*a,**kw):super().__init__(max_workers=3)
    def map(self,fn,iterable):
        todo=list(iterable)
        for i in range(0,len(todo),6):
            if (D/'pause').exists():raise RuntimeError('paused')
            yield from super().map(fn,todo[i:i+6])
            errors=sorted(x.stat().st_mtime for x in C.glob('*.error'))
            if len(errors)>=3 and time.time()-errors[-3]<120:raise RuntimeError('provider unstable, pause')
            if any(read(x)['status'] in (401,403) for x in C.glob('*.error')):raise RuntimeError('check authorization')

def stage(out,arms,score):
    sc,refs=deck.source()
    assert arms and set(arms)<=set(EXTENDED) and len(arms)==len(set(arms))
    before=check_budget()
    archive,lookup=cache(sc,refs,arms)
    by={a:tasks(a,sc,refs) for a in arms}
    for group in by.values():
        for j in group:
            k=(j['id'],j['key'])
            for folder,old in lookup.get(k,[]):
                if k in archive:break
                assert old['pred']==j['pred'] and old['gold']==j['gold']
                rec=replay(sc,old,folder)
                if rec:archive[k]=rec
    requests,dup=arrange(by,archive)
    for j in requests:
        if engine.last(j,C).get('scores') is not None: assert replay(sc,j,C)
    left=sum(bool(j['key']) and engine.last(j,C).get('scores') is None for j in requests)
    schedule=dict(arms=arms,seed=42,cache=dup,ordered=[j['slot'] for j in requests],before=before,left=left,
        cap=CAP,retries=RETRY,source=CFG,scoring=score,inputs={a:sha(D/(a+'.jsonl')) for a in arms})
    dump(out/'schedule.json',schedule)
    print('planned',arms,'left',left,'reused',len(dup),'before',before,flush=True)
    if score:
        assert left+before[0]<=CAP
        assert not (D/'pause').exists()
        if requests:
            def batches(sc,refs):
                assert all(tasks(a,sc,refs)==by[a] for a in arms)
                yield out.name,requests
            with patch.object(engine,'ThreadPoolExecutor',QuietPool):
                engine.execute(D,CAP,RETRY,batches)
    alljobs={j['slot']:j for ls in by.values() for j in ls}
    results={}
    for arm,ls in by.items():
        rec=[]
        for j in ls:
            match=dup.get(j['slot'])
            if match and 'source' in match:
                assert sha(match['source'])==match['sha']
                source=match
            else:
                r=alljobs[match['repeat']] if match else j
                assert (r['id'],r['key'])==(j['id'],j['key'])
                source=replay(sc,r,C)
            rec.append(dict(id=j['id'],index=len(rec),key=j['key'],slot=j['slot'],record=source,reused=bool(match),
                        scores=source['scores'] if source else None))
        lines(out/(arm+'.jsonl'),rec)
        ok=[x for x in rec if x['scores']]
        mu=sum(sum(x['scores'][k] for k in original.KEYS[:4]) for x in ok)/(4*len(ok)) if ok else None
        results[arm]=dict(n=len(rec),valid=len(ok),reused=sum(x['reused'] for x in rec),sha=sha(out/(arm+'.jsonl')),mean4=mu)
    n,r=check_budget()
    summary=dict(after=[n,r],score_calls=n-before[0],total_task=n+128,teacher=ledger(T),grading=ledger(C),
                 results=results,scoring=score,job_plan=sha(out/'schedule.json'),provider=CFG)
    dump(out/'verified.json',summary)
    print(results,n,r)
if __name__=='__main__':
    hidden()
    config()
    mode,*args=sys.argv[1:]
    if mode=='baseline':baseline()
    else:
        assert mode in ('dry','score') and args[0].isalnum()
        d=R/args[0];d.mkdir()
        stage(d,args[1:],mode=='score')
