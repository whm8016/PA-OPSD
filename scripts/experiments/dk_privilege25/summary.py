"""Student-weighted LongTutor score changes, resampled by current question."""
from collections import Counter
from statistics import mean
import sys
import numpy as np
from ..dk_teacher128.compare import ledger
from ..grounded42.compare import contrast, weights
from ..grounded42.readout import key
from ..main24.baseline import METRICS, PAST, retrieval
from . import R, CONTROL, read, rows, lines, dump, sha

def load(arms):
    pool=retrieval()
    paths={label:key(source) for label,source in PAST.items()}
    for arm in arms:
        folder=R/(arm+"_score01")
        info=read(folder/"verified.json")
        assert sha(folder/"scores.jsonl")==info["scores"]
        group=rows(folder/"scores.jsonl")
        assert len(group)==140
        job=CONTROL if arm=="equal" else R/(arm+"_fit01")
        paths[arm]=job/"result/responses.jsonl"
        assert read(job/"verified.json")["sha"]==sha(paths[arm])
        pool[arm]=group
    by_person=[]
    for i,x in enumerate(pool["M0"]):
        by_person.append(dict(i=i+1,id=x["id"],q=x["q"],image=x["image"]))
    for name,items in pool.items():
        for x,item,reply in zip(by_person,items,rows(paths[name]),strict=True):
            assert x["id"]==item["id"]==reply["id"]
            score=item["scores"]
            x[name]=dict(scores=score,value=mean(score[k] for k in METRICS) if score else None,
                         reply=reply["content"],tokens=len(reply["tokens"]))
    return by_person,list(pool)

def summary(arms,tag):
    records,labels=load(arms)
    out=R/tag
    out.mkdir()
    lines(out/"paired.jsonl",records)
    stats={}
    for name in labels:
        ok=[x[name] for x in records if x[name]["scores"]]
        total=sum(x["value"] for x in ok)
        missing=140-len(ok)
        stats[name]=dict(valid=len(ok),mean=total/len(ok),bounds=[(total+c*missing)/140 for c in [1,5]],
            dimensions={k:mean(x["scores"][k] for x in ok) for k in METRICS},
            cap=sum(x[name]["tokens"]==192 for x in records),empty=sum(not x[name]["reply"] for x in records),
            avg_length=mean(x[name]["tokens"] for x in records))
    pairs={}
    for a in arms:
        for b in ("equal","M2","M0","M1"):
            if a==b:
                continue
            q=[x["q"] for x in records]
            assert len(set(q))==92
            values=lambda label:np.array([x[label]["value"] for x in records],dtype=float)
            x,y=values(a),values(b)
            delta=contrast(x,y,q)
            if np.isfinite(x-y).all():
                group,draws,denom=weights(tuple(q))
                d=(draws@np.bincount(group,weights=x-y))/denom
                delta["ci975"]=np.quantile(d,[.0125,.9875]).tolist()
                delta["question_mean"]=float(np.mean(np.bincount(group,weights=x-y)/np.bincount(group)))
            pairs[a+"-"+b]=delta
    usage={"grader":ledger(R/"content/calls"),"review":ledger(R/"reviews")}
    assert usage["grader"]["claims"]<=468 and usage["review"]["claims"]<=152
    reviews=[]
    for f in sorted((R/"live_fit01/result").glob("review_*.json")):
        for z in read(f)["entries"]:
            raw=read(R/"reviews"/(z["key"]+".json"))["choices"][0]
            text=raw["message"]["content"] or ""
            reviews.append(dict(**z,raw=text,choice=text.split("｜")[0].split("|")[0].strip()[:2]))
    lines(out/"reviews.jsonl",reviews)
    metrics=dict(stats=stats,pairs=pairs,usage=usage,review_types=dict(Counter(x["choice"] for x in reviews)),
                 accepted=sum(x["used"] for x in reviews),n=140,questions=92,seed=42,resamples=20000,
                 inputs=sha(out/"paired.jsonl"))
    dump(out/"stats.json",metrics)
    print({k:(x["valid"],x["mean"]) for k,x in stats.items()},pairs,metrics["accepted"])

if __name__=="__main__":
    summary(sys.argv[2:],sys.argv[1])
