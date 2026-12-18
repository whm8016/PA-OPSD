"""Freeze matched-batch reply keys for possible future judging. No network calls."""
from .panel import *
from ..pivot_math.freeze_eval import archive
from collections import Counter
ARMS=['parent16','repair','preserve']
def paths(stage):
    return [SOURCE/'fit01/result/u16.jsonl']+[BASE/stage/'result'/(k+'_dev.jsonl') for k in ARMS[1:]]
def plan(stage,audit):
    assert stage.startswith('fit')
    v=read(BASE/audit/'verified.json')
    o=BASE/stage/'result'
    assert v['ok'] and v['stage']==stage and v['done']==digest(o/'done.json')
    assert checked(o)['entry']==digest(HERE/'learn.py')
    checked(SOURCE/'fit01/result')
    known,anchor,base,protocol=archive()
    known={key:('archive/'+name,value) for key,(name,value) in known.items()}
    assert not set(k for k,_ in known.values())&set(ARMS)
    jobs=[];links=[]
    for i,(sid,x,*group) in enumerate(zip(protocol['ids'],anchor,*(rows(f) for f in paths(stage)),strict=True),1):
        keys={};prior={}
        for arm,y in zip(ARMS,group,strict=True):
            assert x['id']==sid==y['id'] and all(x[k]==y[k] for k in ('prediction','prompt'))
            key=sid,y['content']
            if key not in known:
                known[key]=arm,None
                jobs.append(dict(id=sid,arm=arm,content=y['content']))
            source,score=known[key]
            keys[arm]=source
            if source not in ARMS:prior[source]=score
        links.append(dict(i=i,id=sid,source=keys,prior=prior))
    assert len(links)==140 and len(jobs)==len({(z['id'],z['content']) for z in jobs})
    return jobs,links,protocol

def run(out,stage,audit):
    out.mkdir()
    jobs,links,protocol=plan(stage,audit)
    for f,data in [('jobs',jobs),('links',links)]:
        for z in data:add(out/(f+'.jsonl'),z)
    status=Counter('new' if t['source'][a]==a else 'shared' if t['source'][a] in ARMS else
                   'archive' if t['prior'][t['source'][a]] is not None else 'old_failure' for t in links for a in ARMS)
    assert sum(status.values())==420 and status['new']==len(jobs)
    write(out/'manifest.json',dict(stage=stage,audit=audit,protocol=protocol,jobs=len(jobs),api=0,status=status,
        builder=digest(__file__),batch=16,binding={a:digest(f) for a,f in zip(ARMS,paths(stage),strict=True)},
        jobs_hash=digest(out/'jobs.jsonl'),links_hash=digest(out/'links.jsonl')))
    print(status)
if __name__=='__main__':run(BASE/sys.argv[1],*sys.argv[2:])
