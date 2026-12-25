"""Paired question-cluster bootstrap. Same sampled groups and sizes for both arms."""
import numpy as np

def paired(ids,x,y):
    ids=list(ids);x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    assert x.shape==y.shape==(len(ids),) and np.isfinite(x-y).all() and len(ids)>0
    delta=x-y
    groups,idx=np.unique(np.array(ids,dtype=str),return_inverse=True)
    size=np.bincount(idx);mass=np.bincount(idx,weights=delta)
    ng=len(size);rng=np.random.default_rng(42)
    sample=rng.integers(0,ng,(20000,ng))
    simulated=mass[sample].sum(1)/size[sample].sum(1)
    lo,hi=np.quantile(simulated,[.025,.975])
    return dict(n=len(ids),groups=ng,left=float(x.mean()),right=float(y.mean()),delta=float(delta.mean()),
        low=float(lo),high=float(hi),plus=int((delta>1e-7).sum()),minus=int((delta< -1e-7).sum()),tie=int((np.abs(delta)<=1e-7).sum()))
