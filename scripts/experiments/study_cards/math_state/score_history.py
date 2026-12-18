"""Per-student log loss, crossed cluster sensitivity, calibration and label-free negative controls."""
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score
from . import SEED
from .common import checked,data,lines,dump,MONTHS,ARMS
PAIRS=[("B","A"),("C","B"),("D","C"),("D","B"),("D","E"),("D","A"),("recent","B"),("recent_D","recent")]
def cl_ci(delta,weight,groups,seed=SEED,reps=5000):
    g,idx=np.unique(groups,return_inverse=True)
    if len(g)<2:return None
    agg=np.zeros((len(g),delta.shape[1]+1))
    np.add.at(agg,idx,np.column_stack((delta,np.ones(len(weight))))*weight[:,None])
    rng=np.random.default_rng(seed)
    parts=[]
    for i in range(0,reps,100):
        ix=rng.integers(0,len(g),size=(min(100,reps-i),len(g)))
        sums=agg[ix].sum(axis=1)
        parts.append(sums[:,:-1]/sums[:,-1:])
    return np.quantile(np.vstack(parts),[.025,.975],axis=0).T.tolist()

def analyze(z,reps=5000):
    if not z:return dict(n=0)
    y=np.array([r["y"] for r in z])
    p=np.clip(np.array([[r["p"][k] for k in ARMS] for r in z]),1e-15,1-1e-15)
    loss=-np.where(y[:,None],np.log(p),np.log1p(-p))
    ids=np.array([r["student"] for r in z])
    q=np.array([r["cluster"] for r in z])
    u,j,c=np.unique(ids,return_inverse=True,return_counts=True)
    w=1/(len(u)*c[j])
    assert np.isclose(w.sum(),1)
    acc={}
    for h,k in enumerate(ARMS):
        prob=p[:,h]
        cell=np.minimum(9,(prob*10).astype(int))
        calibration=[]
        ece=0
        for b in range(10):
            mask=cell==b
            if not mask.any():continue
            v=w[mask]/w[mask].sum()
            mean=float(v@prob[mask])
            actual=float(v@y[mask])
            calibration.append(dict(lower=b/10,n=int(mask.sum()),p=mean,y=actual))
            ece+=abs(mean-actual)*w[mask].sum()
        auc=roc_auc_score(y,prob,sample_weight=w) if len(np.unique(y))==2 else None
        acc[k]=dict(logloss=float(w@loss[:,h]),brier=float(w@((prob-y)**2)),ece=float(ece),
                    p=float(w@prob),auc=auc,calibration=calibration)
    delta=np.array([loss[:,ARMS.index(a)]-loss[:,ARMS.index(b)] for a,b in PAIRS]).T
    learner=cl_ci(delta,w,ids,reps=reps)
    item=cl_ci(delta,w,q,reps=reps)
    contrasts={f"{a}-{b}":dict(delta=float(w@delta[:,i]),by_student=learner[i] if learner else None,
        by_template=item[i] if item else None) for i,(a,b) in enumerate(PAIRS)}
    return dict(n=len(z),students=len(u),questions=len({r["q"] for r in z}),templates=len(set(q)),correct=float(w@y),
        active=sum(x["supported"] for x in z),donors=sum(x["donor"] is not None for x in z),changed=sum(x["changed"] for x in z),
        metrics=acc,contrasts=contrasts)

def run(out,folder):
    setting=data.read_json(checked(folder,"verified.json"))
    source=setting["folder"]
    meta=data.read_jsonl(checked(source,"samples.jsonl"))
    truth=data.read_jsonl(checked(source,"outcomes.jsonl"))
    pred=data.read_jsonl(checked(folder,"predictions.jsonl"))
    if setting["mode"]=="full":
        assert [r["index"] for r in pred]==[r["index"] for r in meta if r["month"] in MONTHS]
    results=[]
    for row in pred:
        i=row["index"]
        r=meta[i]
        y=truth[i]
        assert y["student"]==row["student"]==r["student"] and y["q"]==row["q"]==r["q"]
        if row["donor"] is not None:
            donor=meta[row["donor"]]
            assert donor["q"]==row["q"] and donor["student"]!=row["student"] and donor["date"]<r["date"]
        assert all(0<v<1 and np.isfinite(v) for v in row["p"].values())
        results.append(dict(**{k:v for k,v in r.items() if k not in row and k not in ("id","detail")},**row,y=y["y"]))
    lines(out/"paired.jsonl",results)
    strata={"all":lambda r:True,"new":lambda r:r["split"]=="audit",
        "new_supported":lambda r:r["split"]=="audit" and r["supported"],"active":lambda r:r["supported"],
        "empty":lambda r:not r["supported"],"same_calendar_day":lambda r:r["same_day"],
        "cross_day":lambda r:r["supported"] and not r["same_day"],
        "at_least_24h":lambda r:r["supported"] and r["nearest"]>=1,
        "at_least_7d":lambda r:r["supported"] and r["nearest"]>=7,
        "available_donor":lambda r:r["donor"] is not None,"changed":lambda r:r["changed"],
        "new_changed":lambda r:r["split"]=="audit" and r["changed"],
        "ratio":lambda r:r["stratum"]=="ratio","flow":lambda r:r["stratum"]=="flow",
        "anchors":lambda r:r["split"]=="anchor"}
    scores={}
    for key,fn in strata.items():
        rows=[r for r in results if fn(r)]
        s=analyze(rows,5000 if key in ("all","new","active","changed") else 2000)
        scores[key]=s
        if rows:
            print(key,len(rows),s["students"],{k:round(s["contrasts"][k]["delta"],6) for k in ("B-A","C-B","D-C","D-E","recent_D-recent")})
    dump(out/"summary.json",scores)
    dump(out/"settings.json",dict(mode=setting["mode"],source=source,fit=folder,setting=setting,arms=ARMS,
        intervals="paired, percentile, student or cluster (student weights fixed at original values for cluster resampling)",
        seed=SEED,denominator=len(results)))
