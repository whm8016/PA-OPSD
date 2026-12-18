"""Exploratory review capacity, fixed by the number of parent flags. No labels used to set thresholds."""
from pathlib import Path
import sys
import numpy as np
from .paired import predictions,SEEDS
from .prepare import read,save
from .score import ARMS,auc,compare


def quota(z,k):
    # Fractional credit at the tied boundary averages over all randomized tie orders.
    if k==0 or k==len(z):
        return np.full(len(z),float(k>0))
    v=np.sort(z)[k-1]
    before=z<v
    return before.astype(float)+(z==v)*(k-before.sum())/(z==v).sum()


def run(p,d):
    vals=predictions(d)
    for s in SEEDS:
        vals[s,"ordinary"]=dict(np.load(d/f"{s}_ordinary.npz"))
    items=read(p/"eval01/step.json")
    key=read(p/"eval01_stepkey.json")
    index=[key[x["id"]] for x in items]
    y=np.array([x["correct"] for x in index],bool)
    groups=[x["group"] for x in index]
    k=int((vals[42,"start"]["step"]<=0).sum())
    out={}
    for name in ARMS+["ordinary"]:
        a=np.stack([vals[s,name]["step"] for s in SEEDS])
        n=a<=0
        matched=np.stack([quota(z,k) for z in a])
        assert np.allclose(matched.sum(1),k)
        b=vals[42,"start"]["step"]<=0
        out[name]=dict(flags=n.sum(1).tolist(),caught=n[:,~y].sum(1).tolist(),
                       auc=[auc(y,z) for z in a],
                       matched=matched[:,~y].sum(1).tolist(),
                       raw_caught_difference=compare((n.astype(float)-b)*(~y),groups),
                       matched_difference=compare((matched-b)*(~y),groups))
        print(name,out[name]["flags"],out[name]["caught"],out[name]["matched"])
    save(d/"errors.json",dict(n=len(y),errors=int((~y).sum()),budget=k,items=out))


if __name__=="__main__":
    p=Path(sys.argv[1])
    run(p,p/sys.argv[2])
