"""Exploratory: how much of the treatment contrast disappears if the RHS is hidden?"""
from pathlib import Path
import sys
import numpy as np
from .prepare import read,save,stem
from .score import TASKS
from .paired import predictions,SEEDS,draws,summarize


def run(p,d):
    base=predictions(d)
    keys=read(p/"data01/keys.json")
    for seed in SEEDS:
        base[seed,"ordinary"]=dict(np.load(d/f"{seed}_ordinary.npz"))
    names=["start","ordinary","adaptive","frozen","open_uniform","open_adaptive"]
    rng=np.random.default_rng(20261216)
    bs=[]
    s=[]
    flips={}
    for task in TASKS:
        col=[]
        flips[task]={}
        for a in names:
            val=np.stack([base[seed,a][task].astype(float)-base[seed,a][task+"_mask"] for seed in SEEDS])
            z=np.stack([base[seed,a][task+"_z"] for seed in SEEDS])
            choice=z>0
            change=choice[:,:,::2]!=choice[:,:,1::2]
            flips[task][a]=dict(opportunities=change.shape[1]*2,flips=change.sum((1,2)).tolist(),
                                per_branch=(choice==[1,1,0,0]).sum(1).tolist())
            col.append(val)
        col.append(col[names.index("open_uniform")]-col[names.index("ordinary")])
        for arm in ("adaptive","open_uniform"):
            col.append(np.stack([base[seed,arm][task].astype(float)-base[seed,"ordinary"][task+"_mask"] for seed in SEEDS]))
        arr=np.stack(col,-1)
        group=[stem(x["q"]+" "+x["goal"]) for x in keys[task]]
        bs.append(np.concatenate([w@arr.mean(0) for w in draws(group,rng)]))
        s.append(arr.mean(1))
    b=np.mean(bs,0)
    out={k:summarize(np.mean(s,0)[:,j],b[:,j]) for j,k in enumerate(names+["interaction","adaptive_minus_ordinary_masked","open_uniform_minus_ordinary_masked"])}
    print(out["interaction"])
    save(d/"interaction_full.json",dict(visible_minus_masked=out,by_task=flips))


if __name__=="__main__":
    p=Path(sys.argv[1])
    run(p,p/sys.argv[2])
