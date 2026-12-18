"""Fixed, crossed replay. Keep frequency, chronology and overall performance constant."""
import json,shutil,time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.preprocessing import StandardScaler
from . import ROOT,PRIOR,DIR
from .ship import pin
from ..math_state.common import data,checked,lines
from ..math_state.predict_history import model,columns
from ...tutor_repair.task import read,rows,write,digest

DESIGN="061416c5e2196f9c8670dd8f0d41edca258c5057f72311bb13c83af1aeb214ca"

def feature(z,dim):
    """Shared control predictors have no relation-conditioned correct/incorrect split."""
    count=z[...,dim["counts"]]
    hit=count[...,::2]
    n=hit+count[...,1::2]
    stat=z[...,dim["smooth"]].reshape(*n.shape,8)
    lag=np.min(np.where(stat[...,6:]<0,np.inf,stat[...,6:]),axis=-1)
    lag=np.where(n==0,-1,lag)
    assert np.isfinite(lag).all() and np.array_equal(n==0,stat[...,2].astype(bool))
    assert np.allclose(stat[...,0],(hit+1)/(n+2)) and np.allclose(stat[...,1],2/(n+2))
    common=np.concatenate([z[...,dim[k]] for k in ("hist","recent","structure")]+[
                        n,stat[...,2:6].reshape(*n.shape[:-1],-1),lag],axis=-1)
    prior=z[...,dim["recent"].start,None]
    residual=(hit-n*prior)/(n+2)
    return np.concatenate([common,residual],axis=-1)

def run(out,mode,first=None):
    assert mode in ("smoke","full")
    assert digest("docs/LongTutor_研究设计_20261218/LongTutor_学生建模与在策略自蒸馏_研究方案.pdf")==DESIGN
    src="history01"
    need=[(src,x) for x in ("samples.jsonl","counts.json","controls.jsonl","outcomes.jsonl","features.npy")]
    need+=[("fit_history01","samples.jsonl"),("inventory01","items.jsonl"),("more_fit01","predictions.jsonl")]
    manifest={s+"/"+f:digest(checked(s,f)) for s,f in need}
    for name in ("predict_history","common","history","state"):
        shutil.copyfile(DIR.parent/"math_state"/(name+".py"),out/(name+".py"))
        manifest[name]=digest(out/(name+".py"))
    spec=dict(design=DESIGN,plan=digest(ROOT/"执行锁定.md"),code=digest(out/"code"/"state_fit.py"),
              inputs=manifest,seed=1218,api=0,arms=["window","control","own","swap"],scale=[.3,.1],C=1)
    if mode=="full":
        assert spec==read(pin(first,"inputs.json")) and len(rows(pin(first,"steps.jsonl")))==1
    write(out/"inputs.json",spec)
    groups=rows(checked("fit_history01","samples.jsonl"))
    meta=rows(checked(src,"samples.jsonl"))
    keys=rows(checked(src,"outcomes.jsonl"))
    cfg=read(checked(src,"counts.json"))
    donor=rows(checked(src,"controls.jsonl"))
    items={r["q"]:r["body"] for r in rows(checked("inventory01","items.jsonl"))}
    ref={t["index"]:t["p"]["window"] for t in rows(checked("more_fit01","predictions.jsonl"))}
    assert len(ref)==8851 and len(groups)==125
    assert len(meta)==len(keys)==len(donor)==cfg["targets"]
    for i,(a,b,c) in enumerate(zip(meta,keys,donor,strict=True)):
        assert i==a["index"]==b["index"]==c["index"] and all(a[k]==b[k] for k in ("student","q","pos"))
        if c["donor"] is not None:
            x=meta[c["donor"]]
            assert x["student"]!=a["student"] and x["q"]==a["q"] and x["date"]<a["date"]
    text=np.asarray([items[t["q"]] for t in meta],object)
    z=np.load(checked(src,"features.npy"),allow_pickle=False)
    d=columns(cfg["dims"])
    features=feature(z,d)
    # Replace counts only. Aggregate successes, timestamps and support remain fixed.
    old=z[:,0,d["counts"]]
    replace=np.array([c["v"][:6] for c in donor])
    n=old[:,::2]+old[:,1::2]
    assert np.array_equal(n,replace[:,::2]+replace[:,1::2])
    prior=z[:,0,d["recent"].start,None]
    swapped=features[:,0].copy()
    swapped[:,-3:]=(replace[:,::2]-n*prior)/(n+2)
    mask=(swapped[:,-3:]!=features[:,0,-3:]).any(axis=1)
    y=np.array([r["y"] for r in keys])
    preds={};checks=[]
    start=time.monotonic()
    for j,cell in enumerate(groups[:1] if mode=="smoke" else groups):
        tr,te=[np.array(cell[k]) for k in ("train","test")]
        k=cell["feature_variant"]
        assert set(meta[i]["student"] for i in tr).isdisjoint(meta[i]["student"] for i in te)
        assert set(meta[i]["cluster"] for i in tr).isdisjoint(meta[i]["cluster"] for i in te)
        assert max(meta[i]["month"] for i in tr)<min(meta[i]["month"] for i in te)
        assert all(meta[i]["fold"]!=k-1 for i in tr)
        assert all(meta[i]["fold"]==k-1 for i in te)
        tok=TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True)
        train=tok.fit_transform(text[tr])
        test=tok.transform(text[te])
        scale=StandardScaler().fit(features[tr,k])
        def matrix(words,x,limit):
            u=scale.transform(x)
            blocks=[words,u[:,:20]*.3]
            if limit!=20:blocks.append(u[:,20:limit]*.1)
            return hstack(blocks,format="csr")
        scores={};g={}
        for arm,limit in [("window",20),("control",-3),("own",None)]:
            X=matrix(train,features[tr,k],limit)
            testx=matrix(test,features[te,0],limit)
            lr,v,a=model(X,y[tr],testx)
            g[arm]=a;scores[arm]=v
            if arm=="window":
                assert np.allclose(v,[ref[i] for i in te],atol=1e-7,rtol=1e-7)
            if arm=="own":
                alt=lr.predict_proba(matrix(test,swapped[te],limit))[:,1]
                scores["swap"]=alt
                assert np.allclose(alt[~mask[te]],v[~mask[te]],atol=1e-13,rtol=0)
                g["residual_coef"]=lr.coef_[0,-3:].tolist()
        checks.append(dict(key=cell["key"],train=len(tr),test=len(te),audit=g))
        for b,i in enumerate(te.tolist()):
            assert i not in preds
            m=meta[i]
            preds[i]=dict(index=i,key=cell["key"],y=int(y[i]),student=m["student"],q=m["q"],cluster=m["cluster"],
                     split=m["split"],month=m["month"],stratum=m["stratum"],n=n[i].astype(int).tolist(),
                     eligible=bool(n[i].sum()),substituted=bool(mask[i]),donor=donor[i]["donor"],
                     own=features[i,0,-3:].tolist(),swapped=swapped[i,-3:].tolist(),
                     p={a:float(v[b]) for a,v in scores.items()})
        if (j+1)%25==0:print(j+1,len(preds),round(time.monotonic()-start,1),flush=True)
    if mode=="full":assert sorted(preds)==sorted(ref)
    lines(out/"samples.jsonl",groups[:len(checks)])
    lines(out/"steps.jsonl",checks)
    lines(out/"predictions.jsonl",[preds[i] for i in sorted(preds)])
    print(mode,len(preds),sum(x["substituted"] for x in preds.values()))
