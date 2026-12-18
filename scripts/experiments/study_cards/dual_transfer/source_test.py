"""Post hoc source-mix control. Resample item clusters and re-estimate the mixture."""
from .audit import grade
from .freeze import *
import numpy as np
from itertools import combinations

def margin(z,values,which):
    m=np.asarray(z)
    i,j=np.triu_indices(6,1)
    diff=m[:,i]-m[:,j]
    choice=.5+.5*np.sign(diff)
    q,idx=np.unique(which,return_inverse=True)
    n=len(q)
    w=np.random.default_rng(42).multinomial(n,[1/n]*n,10000)
    count=np.vstack([np.ones((1,len(idx))),w[:,idx]])
    den=count.sum(1,keepdims=True)
    # Within every source pair, compare to identical overall proportions of left
    # and right drafts, assigned independently of the student. Center anew per sample.
    p=count@choice/den
    lo=np.zeros(len(count));hi=np.zeros(len(count))
    person=np.zeros((len(idx),6))
    for a in range(0,len(count),128):
        b=slice(a,a+128)
        coef=np.zeros((len(p[b]),len(idx),6))
        for k,(l,r) in enumerate(zip(i,j)):
            d=(choice[:,k][None,:]-p[b,k,None])/15
            coef[:,:,l]+=d
            coef[:,:,r]-=d
        assert np.max(abs(coef.sum(2)))<1e-10
        if a==0:person=coef[0].copy()
        v=coef*count[b,:,None]/den[b,:,None]
        low=np.nan_to_num(values,nan=1.)
        high=np.nan_to_num(values,nan=5.)
        lo[b]=np.minimum(v*low,v*high).sum((1,2))
        hi[b]=np.maximum(v*low,v*high).sum((1,2))
    assert np.max(abs(person.sum(0)))<1e-8
    return dict(bounds=[float(lo[0]),float(hi[0])],ci=[float(np.quantile(lo[1:],.025)),float(np.quantile(hi[1:],.975))],
                q=n,n=len(idx),fractions=p[0].tolist(),ties=int((diff==0).sum()))
def run(out):
    out.mkdir()
    score=BASE/'score02'
    verify(score)
    rec=read(score/'receipt.jsonl')
    z=read(BASE/'freeze01/choices.jsonl')
    docs=read(BASE/'pack01/all.jsonl')
    rows=[(r,v,t) for r,v,t in zip(rec,z,docs,strict=True) if not v['blind']]
    assert len(rows)==86 and all(len(set(v['hashes'][1:]))==6 for _,v,_ in rows)
    values=np.array([[grade(x) for x in r['scores'][1:]] for r,_,_ in rows],float)
    q=[r['qid'] for r,_,_ in rows]
    methods={k:[v[k][1:] for _,v,_ in rows] for k in ['math','ped']}
    methods['short']=[[-len(x) for x in t['texts'][1:]] for _,_,t in rows]
    rep={k:margin(scores,values,q) for k,scores in methods.items()}
    # Fixed-effect check restricted to complete score pairs, each pair equally
    # weighted within the training comparison. Report six-arm pair totals as well.
    by=[]
    for i,j in combinations(range(6),2):
        ok=np.isfinite(values[:,i])&np.isfinite(values[:,j])
        d=values[ok,i]-values[ok,j]
        pair=dict(left=NAMES[i+1],right=NAMES[j+1],n=len(d))
        for k,m in methods.items():
            a=np.array(m)[ok]
            sign=np.sign(a[:,i]-a[:,j])
            pair[k]=float(.5*np.mean((sign-sign.mean())*d))
        by.append(pair)
    write(out/'pairs.jsonl',by)
    save(out/'results.json',rep)
    save(out/'done.json',dict(code=sha(Path(__file__)),input=sha(score/'done.json'),api=0,hashes={f.name:sha(f) for f in out.iterdir()}))
    for k,v in rep.items():print(k,v['bounds'],v['ci'],sum(t[k]>0 for t in by))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
