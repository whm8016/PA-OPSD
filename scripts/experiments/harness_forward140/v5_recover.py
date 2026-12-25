"""Restart a stopped ledger. No repeats of successful official requests. Cool down on gateway errors."""
from .v5_run import R,V,read,rows,sha,save,dump
from ..dk_teacher128.grade import execute,budget,last,deck
from pathlib import Path
from collections import Counter
import sys,time
out=Path(sys.argv[1]);stream=R/'stream01';old=V/'score01'
prior=[R/k for k in sys.argv[2:]]
prior_n=sum(budget(p/'calls')[0] for p in prior);cap=290-prior_n
assert 0<cap<=290 and all((p/'exit.txt').exists() for p in prior)
dump(out/'plan.json',dict(code=sha(Path(__file__)),previous=[p.name for p in prior],previous_n=prior_n,cap=cap,original=sha(old/'results.jsonl')))
cache={}
def tasks(sc,refs):
    ref={z['_key']:sc._norm_text(z['content']) for z in refs}
    d=read(out/'config.json')
    for folder in [old,*prior]:
        cfg=read(folder/'config.json')
        assert all(cfg[k]==d[k] for k in ('commit','sha','helper','gold','model','url','temperature','max_tokens'))
    assert d['model']=='deepseek-v4-flash' and d['url']==deck.GATEWAY
    for j in rows(old/'results.jsonl'):
        assert j['key']==deck.bind(sc,j['pred'],ref[j['id']])==j['result']['key']
        cache[j['key']]=j['result']
    for folder in prior:
        for f in (folder/'calls').glob('*.score'):
            z=read(f)
            if z.get('scores'):cache.setdefault(z['key'],z)
    previous=set(cache)
    stream_jobs=[];deferred=[];failures=0;check=True
    for end in range(10,141,10):
        ready=stream/f'ready{end}.json'
        while not ready.exists():
            if (stream/'exit.txt').exists():raise RuntimeError('stream interrupted')
            time.sleep(7)
        p=stream/f'block{end}.jsonl'
        assert sha(p)==read(ready)['sha']
        jobs=[];todo={}
        for x in rows(p):
            a=sc._norm_text(x['content']);b=ref[x['id']];k=deck.bind(sc,a,b)
            j=dict(arm=x['arm'],slot=f"{x['arm']}_{x['i']:03d}",i=x['i'],id=x['id'],pred=a,gold=b,key=k)
            jobs.append(j)
            if x['arm']=='full':assert k in cache
            if k and k not in cache:todo.setdefault(k,j)
        save(out/f'jobs{end}.jsonl',jobs)
        stream_jobs.extend(jobs)
        queue=list(todo.values())
        while queue and failures<4 and budget(out/'calls')[0]<cap:
            n=1 if check else 20
            chunk=queue[:n];queue=queue[n:]
            yield f'block{end}',chunk
            successes=0
            for j in chunk:
                z=last(j,out/'calls')
                if z.get('scores'):
                    assert z['key']==j['key']
                    cache[j['key']]=z;successes+=1
                else:deferred.append(j)
            check=successes==0
            if check:
                failures+=1
                if failures<4:
                    print('no successful calls, cooldown',failures)
                    time.sleep(90*failures)
            else:failures=0
        print('processed',end,'unique new valid',len(set(cache)-previous),'total calls',prior_n+budget(out/'calls')[0])
    assembled=[dict(**j,result=cache.get(j['key'],{})) for j in stream_jobs]
    save(out/'results.jsonl',assembled)
    save(out/'ungraded.jsonl',[x for x in assembled if not x['result'].get('scores')])
execute(out,cap,15,tasks)
used=Counter()
for folder in [*prior,out]:
    for p in (folder/'calls').glob('*.json'):
        t=read(p);assert t['model']==deck.MODEL
        used.update({k:v for k,v in (t['usage'] or {}).items() if isinstance(v,int)})
z=rows(out/'results.jsonl')
allcalls=[read(p) for folder in [*prior,out] for p in (folder/'calls').glob('*.claim')]
dump(out/'status.json',dict(n=len(z),valid=sum(bool(t['result'].get('scores')) for t in z),calls=[len(allcalls),len(allcalls)-len(set(x['key'] for x in allcalls))],usage=used))
