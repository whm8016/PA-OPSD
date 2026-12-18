"""One adapter per student, decided before writing. Train labels never enter features."""
import sys
import json
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..harness.features import atoms, shared
from ..lesson_rank.pack import ALIGN, OLD, read, load, sha, write, fields
from .exposure import RAW, parse, unpack
from .timeline import timeline


def feature(current, history, card):
    q=parse(current)
    tags=set(q["concepts"])
    words,ops=atoms(current)
    def desc(r):
        t=parse(r)
        s=set(t["concepts"])
        v,u=atoms(r)
        diff=(q["date"]-t["date"]).total_seconds()
        assert diff>0
        return [int(t["result"]=="正确"),shared(s,tags),shared(words,v),shared(ops,u),len(s&tags),
                int(s==tags),int(t["qid"]==q["qid"]),int(r.splitlines()[1][:2]==current.splitlines()[1][:2]),
                np.log1p(diff/86400),int(diff<3600),int(diff<86400)]
    def summarize(items):
        a=np.asarray(items,dtype=float).reshape(-1,11)
        good=a[a[:,0]==1]
        def stats(z):
            return [len(z),*z.max(axis=0),*z.mean(axis=0),z[:,8].min()] if len(z) else [0.]*24
        return stats(a)+stats(good)
    if not all(r in history and parse(r)["date"]<q["date"] for r in card):
        raise ValueError("unverified history")
    a=summarize([desc(v) for v in card])
    eligible=[s for s in history if parse(s)["date"]<q["date"]]
    b=[desc(v) for v in eligible]
    context=[len(words),len(ops),len(tags),int("image_" in current),int("单选" in current),int("填空" in current)]
    return np.array(context+a+summarize(b)+summarize([v for v in b if v[4]>0]),float)


def inputs(row,public):
    cur,h=unpack({"sample_id":row["sample_id"],"messages":row["messages"][:2]})
    header,card,_=fields(public[1]["content"])
    assert header=="当前题\n"+cur+"\n"
    return feature(cur,h,card["可引用历史"])


def label(t):
    return int("on_right" not in t["expanded"] and any(z!="duplicate" for z in t["expanded"]))


def classify(y,p):
    a=np.array(y)
    b=np.array(p)>=0.5
    return dict(n=len(a),actual=int(a.sum()),predicted=int(b.sum()),f1=float(f1_score(a,b,zero_division=0)),
                auc=float(roc_auc_score(a,p)),confusion=confusion_matrix(a,b,labels=[0,1]).tolist())


def fit(name,X,y):
    if name=="logit":
        m=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000,random_state=42))
    else:
        m=ExtraTreesClassifier(n_estimators=400,min_samples_leaf=8,n_jobs=1,random_state=42)
    if name=="random":
        y=np.random.default_rng(42).permutation(y)
    return m.fit(X,y)


def run(src,out):
    assert __debug__
    out.mkdir()
    train=read(OLD/"panel01/train.jsonl")
    raw={r["sample_id"]:r for r in read(RAW)}
    info=[timeline(raw[r["id"]],r["public"],r["content"])[0] for r in train]
    assert info==read(src/"timeline02/train.jsonl")
    X=np.stack([inputs(raw[r["id"]],r["public"]) for r in train])
    y=np.array(list(map(label,info)))
    q=np.array([r["qid"] for r in info])
    assert len(raw)==len(train)==420 and len(set(q))==112
    folds=list(GroupKFold(5).split(X,y,q))
    train_rows=[dict(id=t["id"],qid=t["qid"],y=int(yy)) for t,yy in zip(info,y,strict=True)]
    scores={}
    models={}
    for name in ("main","card","logit","random"):
        x=X[:,:54] if name=="card" else X
        oof=np.full(len(y),np.nan)
        for f,(idx,val) in enumerate(folds):
            assert not set(q[idx]) & set(q[val])
            oof[val]=fit(name,x[idx],y[idx]).predict_proba(x[val])[:,1]
            for j in val:
                train_rows[j].update(fold=f,**{name:float(oof[j])})
        assert np.isfinite(oof).all()
        scores[name]=classify(y,oof)
        print(name,scores[name])
        models[name]=fit(name,x,y)
    np.save(out/"train.npy",X)
    write(out/"oof.jsonl",train_rows)
    joblib.dump(models["main"],out/"main.joblib")
    dev=read(ALIGN/"panel01/inputs/dev.jsonl")
    prom=read(RAW.parent/"dev_prompts.jsonl")
    assert len(dev)==len(prom)==140 and [t["id"] for t in dev]==[t["sample_id"] for t in prom]
    assert all(set(t)=={"id","prediction","public"} for t in dev)
    assert not {t["id"].split("||")[0] for t in train} & {t["id"].split("||")[0] for t in dev}
    dx=np.stack([inputs(t,r["public"]) for t,r in zip(prom,dev,strict=True)])
    qdev=[parse(unpack(t)[0])["qid"] for t in prom]
    assert len(set(qdev))==92 and not set(qdev)&set(q)
    probs={k:m.predict_proba(dx[:,:54] if k=="card" else dx)[:,1] for k,m in models.items()}
    np.save(out/"dev.npy",dx)
    rows=[]
    for i,d in enumerate(dev):
        pred={k:float(v[i]) for k,v in probs.items()}
        rows.append(dict(id=d["id"],qid=qdev[i],p=pred,
                         choices={k:("repair" if v>=0.5 else "uniform") for k,v in pred.items()}))
    write(out/"dispatch.jsonl",rows)
    hashes={str(f):sha(f) for f in (Path(__file__),src/"分流预案.md",out/"main.joblib",out/"dispatch.jsonl",
              out/"train.npy",out/"dev.npy",out/"oof.jsonl",RAW,RAW.parent/"dev_prompts.jsonl",
              OLD/"panel01/train.jsonl",ALIGN/"panel01/inputs/dev.jsonl")}
    (out/"lock.json").write_text(json.dumps(dict(cv=scores,hashes=hashes),ensure_ascii=False,indent=2),"utf8")
    print("changed", {k:int((v>=0.5).sum()) for k,v in probs.items()})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
