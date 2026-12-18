"""Independent endpoint enumeration and least-squares replication, no judge."""
from .pack import *
from ..time_binding.pack import PACK,split,q,H
from itertools import product
import numpy as np

def check(rows,summary):
    keys=['history_score','strategy_score','coherence_score','comprehension_score']
    out={}
    for tag,res in summary.items():
        k,a,b=tag.split('_')
        g=[x for x in rows if int(x['possible'])==int(k) and x['role'] in [a,b]]
        users=sorted({x['id'] for x in g if x['role']==a}&{x['id'] for x in g if x['role']==b})
        g=[x for x in g if x['id'] in users]
        counts=Counter(x['id'] for x in g)
        assert len(users)==res['paired']['n'] and len(set(x['q'] for x in g))==res['paired']['questions']
        miss=[i for i,x in enumerate(g) if not x['score']]
        assert len(miss)==res['paired']['missing']<=10
        values=np.zeros((len(g),6))
        for i,x in enumerate(g):
            if i in miss:continue
            v=[x['score'][k] for k in keys]
            values[i]=v+[sum(v)/4,x['score']['overall_score']]
        patterns=list(product([1,5],repeat=len(miss)))
        ys=np.broadcast_to(values,(len(patterns),*values.shape)).copy()
        ys[:,miss,:]=np.array(patterns)[:,:,None]
        means=[]
        for u in users:
            def group(role):
                idx=[i for i,x in enumerate(g) if x['role']==role and x['id']==u]
                return ys[:,idx].mean(axis=1)
            means.append(group(a)-group(b))
        pair=np.mean(means,axis=0)
        # Fit intercept + treatment + omitted-category indicators with a single pseudoinverse.
        names=sorted({s for x in g for s in x['sources']})
        design=[];w=[];idx=[]
        for i,x in enumerate(g):
            for s in x['sources']:
                w.append(1/(len(x['sources'])*counts[x['id']]))
                design.append([1,x['role']==a]+[x['id']==u for u in users[1:]]+[s==v for v in names[1:]])
                idx.append(i)
        root=np.sqrt(w)
        coeff=np.linalg.pinv(root[:,None]*np.array(design))[1]*root
        adjusted=np.einsum('n,knj->kj',coeff,ys[:,idx])
        assert np.allclose(coeff@np.array(design),np.eye(len(design[0]))[1])
        for key,y in [('paired',pair),('adjusted',adjusted)]:
            np.testing.assert_allclose([y.min(0),y.max(0)],res[key]['bounds'],atol=1e-9)
        out[tag]=dict(n=len(users),patterns=len(patterns),drafts=dict(Counter(x['role'] for x in g)))
    return out
def run(out):
    out.mkdir()
    for f in ['score01','ground01']:verify(BASE/f)
    rows=read(BASE/'ground01/replies.jsonl')
    links=read(TB/'limits03/paired.jsonl')
    for x in rows:
        z=links[x['number']-1]
        assert [z[k] for k in ['id','q','possible']]==[x[k] for k in ['id','q','possible']]
    audit=check(rows,load(BASE/'score01/results.json'))
    train=read(PACK/'train.jsonl')
    assert len(train)==420
    pool=[{q(split(x)[0]) for x in train},{q(h) for x in train for h in split(x)[1][H]},
          set().union(*(mentioned(x['reference']) for x in train))]
    sub=[x for x in rows if x['adjacent']]
    assert all(x['first'] in x['absent'] and abs(int(x['first'])-int(x['q']))==1 for x in sub)
    count=lambda g:dict(n=len(g),students=len({x['id'] for x in g}),questions=len({x['q'] for x in g}),
        old_ids=len({x['first'] for x in g}),current_in_train=sum(x['q'] in pool[0] for x in g),
        prev=sum(int(x['first'])<int(x['q']) for x in g),
        overlap=[sum(x['first'] in p for x in g) for p in pool],
        union=sum(x['first'] in set.union(*pool) for x in g),
        pattern=dict(Counter(''.join(str(int(x['first'] in p)) for p in pool) for x in g)))
    exposure=count(sub)
    print(audit['0_direct_number'],exposure)
    save(out/'done.json',dict(api=0,audit=audit,train=sha(PACK/'train.jsonl'),exposure=exposure,absent=count([x for x in rows if x['absent'] and x['first'] in x['absent']]),
        code=sha(Path(__file__)),source=sha(BASE/'ground01/done.json')))
if __name__=='__main__':run(BASE/sys.argv[1])
