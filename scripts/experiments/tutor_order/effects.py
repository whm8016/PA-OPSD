"""Verify the common path up to the first intervention, step by step."""
from .study import *
def run(o,stage):
    o.mkdir();b=o.parent;d=b/stage/'result';src=b/(stage+'_in')
    assert read(b/('audit_'+stage)/'passed.json')['passed']
    assert digest(b/'fit04/worker.py')==digest(b/stage/'worker.py')==digest(HERE/'worker.py')
    for k in ('files','prior','parent','order','veto','plan','pre','seed'):
        assert read(src/'manifest.json')[k]==read(b/'fit04_in/manifest.json')[k]
    assert digest(b/'veto.json')==read(src/'manifest.json')['veto']
    obs=rows(d/'steps.jsonl');routes={z['tag']:z for z in rows(d/'routes.jsonl')}
    fixed,live=[[z for z in obs if z['tag'].startswith(k)] for k in ['fixed','live']]
    changes=[];aligned=0
    for j,(x,y) in enumerate(zip(fixed,live,strict=True),1):
        assert x['ids']==y['ids'] and x['tokens']==y['tokens'] and x['weights']==y['weights']
        ids=[v for v in x['ids'] if routes[x['tag']]['route'][str(v)]!=routes[y['tag']]['route'][str(v)]]
        assert bool(ids)==(x['labels']!=y['labels'])
        if ids:changes.append(dict(step=j,ids=ids))
        if not changes:
            assert dict(x,tag=y['tag'])==y
            aligned+=1
    tags=list(routes)
    summary={}
    for k in ARMS:
        steps=[x for x in obs if x['tag'].startswith(k)]
        for j in range(1,4):
            tag=k+str(j)
            ys=rows(d/(tag+'.jsonl'))
            assert len(ys)==19
            v=read(d/(tag+'_receipt.json'))
            summary[tag]=dict(delta=v['delta'],effective=v['effective'],sha=v['sha'],avg=sum(len(t['tokens']) for t in ys)/19,
                cap=sum(len(t['tokens'])==192 for t in ys),M=sum(s=='M' for s in routes[tag]['route'].values()),
                starts=sum(y['content'].startswith('这道题') for y in ys))
        assert len(steps)==24 and sum(x['tokens'] for x in steps)==4419
    for x in rows(d/'policies.jsonl'):
        if x['tag'].startswith('live'):
            add(o/'measurement.jsonl',{key:x[key] for key in ('tag','i','choice','harm_h','harm_m','scores')})
    z=dict(aligned=aligned,changes=changes,arms=summary,max_shift=max(v.get('shift',0) for v in obs),
           grad_error=max(v['err'] for v in obs),smallest_grad=min(min(g) for v in obs for g in v['part']))
    write(o/'summary.json',z);print({k:v for k,v in z.items() if k!='arms'})
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
