from .revise import *
from ..tutor_transfer.exposure import stem,q
import random
def pool():
    proof=exposed([e for u in source() for e in u['context']])
    skip={x['i'] for r in (1,2,3) for x in read(PRE/f'fit01/result/live{r}_examples.json')}
    data=rows(PRE/'panel01/train.jsonl')
    assert digest(PRE/'panel01/train.jsonl')==read(PRE/'panel01/manifest.json')['files']['train.jsonl']
    ts=[t for t in data if any(facts(t)[1:]) and t['i'] not in skip and not any(hits(e,proof) or 'image_' in e for e in elements(t))]
    assert len(ts)==116 and len({t['id'].split('||')[0] for t in ts})==116
    assert all(date(u)<date(elements(t)[0]) for t in ts for u in elements(t)[1:])
    return ts
def groups(need=(16,12,24)):
    ts=pool();idx={t['i']:t for t in ts}
    avoid={t['i'] for ls in cohort() for t in ls}
    qids={i:facts(t)[0] for i,t in idx.items()}
    keys={i:{(0,q(e)) for e in elements(t)}|{(1,stem(e)) for e in elements(t)} for i,t in idx.items()}
    import numpy as np
    from scipy.optimize import milp,Bounds,LinearConstraint
    from scipy.sparse import coo_matrix
    labels=['gate','reserve','fit']
    pairs=[(k,i) for k in labels for i in idx if k=='fit' or i not in avoid]
    constraints=[];lo=[];hi=[]
    def row(js,l,h):
        constraints.append(js);lo.append(l);hi.append(h)
    for k,n in zip(labels,need):
        row([j for j,x in enumerate(pairs) if x[0]==k],n,n)
    for j,(k,i) in enumerate(pairs):
        for z,(l,u) in enumerate(pairs[:j]):
            if (l!=k and keys[u]&keys[i]) or (l==k and k!='fit' and qids[u]==qids[i]):row([j,z],0,1)
    rr=[(j,u) for j,vs in enumerate(constraints) for u in vs]
    mat=coo_matrix((np.ones(len(rr)),tuple(zip(*rr))),shape=(len(lo),len(pairs)))
    fit=milp(np.zeros(len(pairs)),integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(mat,lo,hi),options={'time_limit':12.0})
    if fit.x is None:raise ValueError(fit.message)
    g={k:[] for k in labels}
    for (k,i),v in zip(pairs,fit.x):
        if v>0.5:g[k].append(idx[i])
    rng=random.Random(121749)
    for k,n in zip(labels,need):
        assert len(g[k])==n
        rng.shuffle(g[k])
    return 'milp-feasible',g
def skill(b):
    d=b/'derive03'
    assert read(d/'done.json')['sha']==digest(d/'answers.jsonl') and rows(d/'jobs.jsonl')==next_jobs()
    x,=rows(d/'answers.jsonl');assert x['ok']
    v=x['value'];verify(v,next_jobs()[0]);return v
def build(o):
    trial,gs=groups()
    o.mkdir();write(o/'skill.json',skill(o.parent))
    for x in source():add(o/'sources.jsonl',x)
    for k,ts in gs.items():
        for t in ts:add(o/(k+'.jsonl'),t)
        print(k,len(ts),len(set(facts(t)[0] for t in ts)))
    write(o/'receipt.json',dict(trial=trial,seed=121749,files={f.name:digest(f) for f in o.iterdir()},parent=digest(START)))
if __name__=='__main__':build(Path(sys.argv[1]))
