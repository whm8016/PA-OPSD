"""Paired estimates on the same items and seeds. Never pool individual versions as i.i.d."""
from collections import defaultdict
from itertools import combinations
import sys
import numpy as np
from .prepare import read, save, stem, Path
from .score import TASKS, ARMS, compare

SEEDS = (42, 314, 2718)
COMP = [
    ("adaptive", "start"), ("adaptive", "start_mask"),
    ("adaptive", "frozen"), ("adaptive", "uniform"),
    ("adaptive", "adaptive_mask"), ("adaptive_mask", "start_mask"),
    ("open_adaptive", "open_frozen"), ("open_adaptive", "open_uniform"),
    ("open_uniform", "start"), ("open_uniform", "start_mask"),
    ("open_frozen", "start_mask"), ("frozen", "start_mask"),
]


def draws(groups, rng, n=10000):
    _, idx = np.unique(groups, return_inverse=True)
    m = idx.max()+1
    for _ in range(n//100):
        u = rng.integers(0, m, (100,m))
        count = np.bincount((u + np.arange(100)[:,None]*m).ravel(),
                            minlength=100*m).reshape(100,m)
        w = count[:,idx.reshape(-1)]
        yield w / w.sum(1,keepdims=True)


def summarize(seed_means, boot):
    return dict(mean=float(np.mean(seed_means)), seeds=seed_means.tolist(),
                ci=np.quantile(boot, [.025,.975]).tolist(),
                ci_three=np.quantile(boot, [.025/3,1-.025/3]).tolist())


def macro(sets, keys):
    dns, intervals = [], []
    rng = np.random.default_rng(20261216)
    for task in TASKS:
        m = sets[task]
        delta = np.stack([m[a].astype(float)-m[b] for a,b in COMP], -1)
        groups = [stem(k["q"]+" "+k["goal"]) for k in keys[task]]
        dns.append(delta.mean(1))
        table = delta.mean(0)
        intervals.append(np.concatenate([w @ table for w in draws(groups,rng)]))
    s, ci = np.mean(dns,0), np.mean(intervals,0)
    return {a+"-"+b:summarize(s[:,j],ci[:,j]) for j,(a,b) in enumerate(COMP)}


def matched(items):
    bank = defaultdict(list)
    for i,x in enumerate(items):
        bank[x["a"],x["b"],tuple(sorted([x["wrong"],x["op"]]))].append(i)
    return [(i,j) for row in bank.values() for i,j in combinations(row,2)
            if items[i]["op"]!=items[j]["op"]]


def opposite(sets, keys, tasks):
    items = [x for t in tasks for x in keys[t]]
    pairs = matched(items)
    idx = np.asarray(pairs)
    groups = [str((items[i]["a"],items[i]["b"])) for i,_ in pairs]
    matrices = {}
    results = {}
    for arm in sets["test"]:
        ok = np.concatenate([sets[t][arm] for t in tasks],1)
        v = ok[:,idx].all(2)
        matrices[arm] = v.astype(float)
        results[arm] = dict(wins=v.sum(1).tolist(), mean=v.mean().item())
    diffs = {a+"-"+b:compare(matrices[a]-matrices[b],groups) for a,b in COMP}
    return dict(n=len(idx), distinct=int(len(set(idx.ravel()))), clusters=len(set(groups)),
                pairs=[[items[i]["uid"],items[j]["uid"]] for i,j in pairs],
                results=results, contrasts=diffs)


def predictions(d):
    vals = {}
    for seed in SEEDS:
        for arm in ARMS:
            n = 42 if arm=="start" else seed
            tag = read(d/f"{n}_map.json")[arm]["source"]
            with np.load(d/f"{n}_{tag}.npz") as npz:
                vals[seed,arm]=dict(npz)
    return vals


def step_eval(root, vals):
    key = read(root/"eval01_stepkey.json")
    sample = read(root/"eval01/step.json")
    y = np.array([int(key[x["id"]]["correct"]) for x in sample])
    groups = [key[x["id"]]["group"] for x in sample]
    def f1(m):
        return m[...,0]*2 / (2*m[...,0]+m[...,1]+m[...,2]).clip(min=1e-12)/2 + m[...,3]*2 / (2*m[...,3]+m[...,1]+m[...,2]).clip(min=1e-12)/2
    preds = np.array([[vals[s,a]["step"]>0 for s in SEEDS] for a in ARMS])
    cells = (y*2+preds).reshape(-1,len(y))
    mat = np.eye(4)[cells].transpose(1,0,2).reshape(len(y),-1)
    scores = f1(mat.mean(0).reshape(len(ARMS),len(SEEDS),4))
    bs=[]
    for w in draws(groups,np.random.default_rng(42)):
        bs.append(f1((w @ mat).reshape(len(w),len(ARMS),len(SEEDS),4)).mean(-1))
    bs=np.concatenate(bs)
    contrasts={}
    for i,a in enumerate(ARMS):
        contrasts[a+"-start"]=summarize(scores[i]-scores[0],bs[:,i]-bs[:,0])
    return dict(clusters=len(set(groups)),n=len(y),labels=np.bincount(y).tolist(), contrasts=contrasts)


def main(root, d):
    keys = read(root/"data01/keys.json")
    vals = predictions(d)
    sets = {t:{a+suffix:np.stack([vals[s,a][t+suffix] for s in SEEDS])
                for a in ARMS for suffix in ["","_mask"]} for t in TASKS}
    a=macro(sets,keys)
    b=opposite(sets,keys,TASKS)
    c=opposite(sets,keys,["test","svamp"])
    assert b["n"]==163 and c["n"]==134
    natural=step_eval(root,vals)
    save(d/"paired.json",dict(equal_task=a,matched=b,english=c,step=natural))
    for group in [a,b["contrasts"],natural["contrasts"]]:
        for k,v in group.items():
            if k.startswith("adaptive-") or k.startswith("open_adaptive-"):
                print(k, np.round([v["mean"],*v["ci"]],4))


if __name__=="__main__":
    p=Path(sys.argv[1])
    main(p,p/sys.argv[2])
