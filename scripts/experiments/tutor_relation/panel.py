from .source import *
import random
def pool():
    data=PRE/'panel01/train.jsonl'
    assert digest(data)==read(data.parent/'manifest.json')['files'][data.name]
    skip={x['i'] for r in (1,2,3) for x in read(PRE/f'fit01/result/live{r}_examples.json')}
    seen=exposed([e for t in sources() for e in elements(t)])
    ts=[t for t in rows(data) if t['i'] not in skip and not any(hits(e,seen) or 'image_' in e for e in elements(t)) and any(facts(t)[1:])]
    assert all(date(e)<date(elements(t)[0]) for t in ts for e in elements(t)[1:])
    assert len(ts)==len({t['id'].split('||')[0] for t in ts})
    return ts
def groups(need=(12,10,12)):
    ts=pool();idx={t['i']:t for t in ts}
    avoid=set()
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

if __name__=='__main__':
    o=Path(sys.argv[1]);o.mkdir()
    kind,gs=groups()
    gs['source']=sources()
    for k,ts in gs.items():
        proof=exposed([e for j,g in gs.items() if j!=k for t in g for e in elements(t)])
        assert not any(hits(e,proof) for t in ts for e in elements(t))
        for t in ts:add(o/(k+'.jsonl'),t)
        print(k,len(ts),len(set(facts(t)[0] for t in ts)))
    write(o/'receipt.json',dict(trial=kind,seed=121749,files={f.name:digest(f) for f in o.iterdir()},parent=digest(START)))
    write(o.parent/'binding.json',dict(parent=digest(START),device='local'))
