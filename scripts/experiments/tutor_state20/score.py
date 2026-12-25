"""Compute fixed, personal probabilities, equal-person Brier scores and intervals."""
from collections import Counter
import numpy as np
from . import METHODS, K


def run(seq):
    assert seq and all(t["n"]>=20 and t["y"] in (0,1) for t in seq)
    n=len(seq)
    y=np.array([x["y"] for x in seq])
    p=np.array([x["baseline"] for x in seq])
    last=np.array([x["when"]==seq[-1]["when"] for x in seq])
    k=np.array(K)[:,None]
    out={}
    def metrics(probs,hit):
        assert probs.shape==(len(k),n) and 0<probs.min() and probs.max()<1
        brier=(probs-y)**2
        return dict(n=n,hit=int(hit.sum()),last=int(last.sum()),
                    score=brier.mean(1).tolist(),last_score=brier[:,last].mean(1).tolist(),
                    hit_error=brier[:,hit].sum(1).tolist(),hit_base=float(((p[hit]-y[hit])**2).sum()))
    out["personal"]=metrics(np.tile(p,(len(K),1)),np.ones(n,dtype=bool))
    for key in METHODS[1:]:
        right,count,hit=np.array([x["stats"][key] for x in seq]).T
        probs=(right[None,:]+k*p[None,:])/(count[None,:]+k)
        # Use exact personal probability when no similar evidence exists.
        probs[:,hit==0]=p[hit==0]
        out[key]=metrics(probs,hit>0)
    return out


def choose(people):
    return {m:K[int(np.mean([z["metrics"][m]["score"] for z in people],axis=0).argmin())] for m in METHODS}


def paired(diff):
    z=np.asarray(diff)
    idx=np.random.default_rng(42).integers(0,len(z),size=(20000,len(z)))
    return dict(n=len(z),delta=float(z.mean()),
                better=int((z< -1e-12).sum()),worse=int((z>1e-12).sum()),same=int((np.abs(z)<=1e-12).sum()),
                ci=np.quantile(z[idx].mean(axis=1),[.025,.975]).tolist())


def report(people,params):
    stat={}
    scores={}
    last={}
    for name in METHODS:
        a=[x["metrics"][name] for x in people]
        j=K.index(params[name])
        scores[name]=np.array([x["score"][j] for x in a])
        last[name]=np.array([x["last_score"][j] for x in a])
        used=sum(x["hit"] for x in a)
        stat[name]=dict(k=0 if name=="personal" else K[j],
            usable_people=sum(x["hit"]>0 for x in a),hits=used,n=sum(x["n"] for x in a),
            active_delta=sum(x["hit_error"][j]-x["hit_base"] for x in a)/used if used else None,
            brier=float(scores[name].mean()),final=float(last[name].mean()))
    for name in METHODS:
        stat[name]["diff"]={k:paired(scores[name]-scores[k]) for k in ("personal","tag","branch") if k!=name}
        stat[name]["final_diff"]={k:paired(last[name]-last[k]) for k in ("personal","tag","branch") if k!=name}
    return stat


def trace_groups(traces):
    out={}
    for kind in ("all","visible"):
        sub=[[x for x in y["trace"] if kind=="all" or x["visible"]] for y in traces]
        scores={m:dict(n=sum(t[m] for v in sub for t in v),
              people=sum(any(t[m] for t in v) for v in sub),
              positive=sum(any(t[m] and t["y"] for t in v) for v in sub),
              negative=sum(any(t[m] and not t["y"] for t in v) for v in sub),
              mixed=sum({t["y"] for t in v if t[m]}=={0,1} for v in sub))
              for m in ("tag","branch","leaf","form","structure")}
        depth=dict(Counter(x["prefix"] for v in sub for x in v))
        scores.update(n=sum(map(len,sub)),prefix=depth,
              only_coarse=sum(any(x["tag"] for x in v) and not any(x["branch"] for x in v) for v in sub),
              coarse=sum(x["tag"] and not x["branch"] for v in sub for x in v))
        out[kind]=scores
    return out
