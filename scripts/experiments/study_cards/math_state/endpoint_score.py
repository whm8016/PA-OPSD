"""Reload and predict every public query before opening endpoint references."""
from collections import Counter
import joblib
import numpy as np
from scipy.sparse import hstack
from . import SEED
from .common import checked,public,data,src,root,TRAIN,lines,dump
from .endpoint import make_x,one,readout,NAMES,WEIGHT,nuisance
from ..harness.experiment import summary
LABELS=["Conceptual Gap","Procedural Error","Recall Failure","Transfer Deficit"]

def replay(model,rows):
    pred=[dict(id=x["id"],q=x["q"],index=i+420) for i,x in enumerate(rows)]
    alt,donors=nuisance(rows,list(range(len(rows))))
    for name,bundle in model.items():
        X=make_x(rows,name=="original")
        tok,scale=bundle["transform"]
        basic=hstack([tok.transform(X[0]),scale[0].transform(X[1]),.3*scale[1].transform(X[2])],format="csr")
        suffix=WEIGHT*scale[2].transform(X[3])
        for key,(clf,end) in bundle["models"].items():
            z=hstack([basic,suffix[:,:end]],format="csr") if end else basic
            y=readout(bundle["tree"],X[2],clf.predict(z))
            for x,v in zip(pred,y,strict=True):x[key]=v
            if key=="D":
                z=hstack([basic,WEIGHT*scale[2].transform(alt)],format="csr")
                y=readout(bundle["tree"],X[2],clf.predict(z))
                for i,(x,v) in enumerate(zip(pred,y,strict=True)):
                    d=donors[i]
                    x.update(E=v,changed=d["changed"],donor=d["donor"]+420 if d["donor"] is not None else None)
    return pred

def analyze(z):
    arms=list(NAMES)+(["released","writer"] if "released" in z[0] else [])
    groups,j=np.unique([r["q"] for r in z],return_inverse=True)
    rng=np.random.default_rng(SEED)
    W=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
    sims={}
    stats={}
    y=[r["gold"] for r in z]
    for key in arms:
        pred=[r[key] for r in z]
        s=summary(y,pred)
        table=np.zeros((len(groups),4,5),int)
        for i,(a,b) in enumerate(zip(y,pred,strict=True)):
            table[j[i],LABELS.index(a),4 if not b else LABELS.index(b)]+=1
        matrix=table.sum(0)
        assert matrix.sum()==len(z)==s["total"] and np.trace(matrix)==s["correct"]
        for k,label in enumerate(LABELS):
            c=s["classes"][label]
            assert c["support"]==matrix[k].sum()
            c["recall"]=c["correct"]/c["support"] if c["support"] else None
        stats[key]=dict(**s,matrix=matrix.tolist())
        draws=(W@table.reshape(len(groups),20)).reshape(-1,4,5)
        tp=np.diagonal(draws,axis1=1,axis2=2)
        sims[key]=np.c_[tp.sum(1)/draws.sum((1,2)),(2*tp/np.maximum(draws.sum(2)+draws.sum(1)[:,:4],1)).mean(1)]
    pairs={}
    for a,b in [("A","original"),("B","A"),("C","B"),("D","C"),("D","A"),("D","E"),("D","original"),("D","released")]:
        if b not in arms:continue
        changes=Counter(int(r[a]==r["gold"])-int(r[b]==r["gold"]) for r in z)
        pairs[a+"-"+b]=dict(win=changes[1],loss=changes[-1],changed=sum(r[a]!=r[b] for r in z),
            different=[r["index"]+1 for r in z if r[a]!=r[b]],
            ci_acc_macro=np.quantile(sims[a]-sims[b],[.025,.975],axis=0).T.tolist())
    return dict(n=len(z),questions=len(groups),labels=LABELS+["missing (column only)"],scores=stats,pairs=pairs,
        with_history=sum(r["supported"] for r in z),donor=sum(r["donor"] is not None for r in z),
        swapped_state=sum(r["changed"] for r in z))

def run(out,folder):
    fit=data.read_json(checked(folder,"settings.json"))
    assert fit["code"]==data.digest(out/"code"/"endpoint.py")
    rows=data.read_jsonl(checked(fit["prep"],"public.jsonl"))
    replayed=[one(p,c,h) for p,c,h in public(True)[420:]]
    assert replayed==rows[420:]
    blind=replay(joblib.load(checked(folder,"model.joblib")),replayed)
    assert blind==data.read_jsonl(checked(folder,"blind.jsonl"))
    older=data.read_jsonl(root/"harness_release_20261216_r2/public.jsonl")
    for r,old in zip(blind,older,strict=True):
        assert r["id"]==old["id"] and r["original"]==old["prefix_candidate"]
        r.update(released=old["prediction"],writer=old["baseline"])
    lines(out/"public_predictions.jsonl",blind)
    z=data.read_jsonl(checked(folder,"oof.jsonl"))+blind
    gold=[dict(sample_id=s["sample_id"],target=data.assistant_target(s)) for file in [TRAIN,src/"stage2.jsonl"]
          for s in data.read_jsonl(file)]+data.read_jsonl(src/data.DEV_REFERENCES)
    for i,(r,g,v) in enumerate(zip(z,gold,rows,strict=True)):
        assert r["index"]==i and r["id"]==g["sample_id"]==v["id"]
        r.update(gold=g["target"]["diagnosis"],supported=bool(v["detail"]),omitted=v["omitted"])
    lines(out/"paired.jsonl",z)
    results={}
    for key,items in (("oof",z[:420]),("stage",z[420:560]),("dev",z[560:])):
        a=results[key]=analyze(items)
        print(key,{k:(v["correct"],round(v["macro_f1"],5),v["classes"][LABELS[-1]]["correct"]) for k,v in a["scores"].items()})
        print("D-A",a["pairs"]["D-A"],"supported",a["with_history"],"swapped",a["swapped_state"])
    dump(out/"results.json",results)
    dump(out/"receipt.json",dict(validation="诊断单项离线复核",api=0,public_replay=len(blind),source=folder,hash=data.digest(checked(folder,"blind.jsonl")),
        stage=data.digest(src/"stage2.jsonl"),dev=data.digest(src/data.DEV_REFERENCES)))
