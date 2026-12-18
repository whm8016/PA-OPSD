"""Crossed learner and template validation with a strictly forward fitting clock."""
import collections
import hashlib
import time
import joblib
import numpy as np
import sklearn
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .common import checked,data,dump,lines,MONTHS,ARMS
from . import SEED

# Fixed scales. Each addition leaves every other column and its scale untouched.
SCALES={"hist":.3,"structure":.1,"counts":.1,"smooth":.1,"recent":.3}
COLS={"A":["hist"],"B":["hist","structure"],"C":["hist","structure","counts"],
      "D":["hist","structure","counts","smooth"],"recent":["hist","structure","recent"],
      "recent_D":["hist","structure","recent","counts","smooth"]}

def columns(dims):
    start=0
    idx={}
    for k in SCALES:
        idx[k]=slice(start,start+dims[k])
        start+=dims[k]
    return idx

def model(z,y,te):
    lr=LogisticRegression(C=1,max_iter=1500,tol=1e-6,random_state=SEED)
    lr.fit(z,y)
    def grad(p,w):
        res=p-y
        return float(np.linalg.norm(np.r_[z.T@res+w,res.sum()])/len(y))
    start=grad(np.full(len(y),.5),0)
    end=grad(lr.predict_proba(z)[:,1],lr.coef_[0]/lr.C)
    p=lr.predict_proba(te)[:,1]
    assert np.array_equal(lr.classes_,[0,1]) and np.allclose(p,expit(te@lr.coef_[0]+lr.intercept_[0]))
    assert 0<=end<start and max(lr.n_iter_)<lr.max_iter and np.linalg.norm(lr.coef_)>0
    return lr,p,dict(initial=start,final=end,iterations=int(max(lr.n_iter_)),weight_norm=float(np.linalg.norm(lr.coef_)),
                     intercept=float(lr.intercept_[0]),sha=hashlib.sha256(lr.coef_.tobytes()+lr.intercept_.tobytes()).hexdigest())

def trial(text,features,controls,ix,tr,te,k,y,save=None):
    tok=TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True)
    train_words=tok.fit_transform(text[tr])
    words=tok.transform(text[te])
    X=features[tr,k+1]
    W=features[te,0]
    scaling=StandardScaler().fit(X)
    alt=W.copy()
    alt[:,ix["counts"].start:ix["smooth"].stop]=controls[te]
    train,test,swap=map(scaling.transform,[X,W,alt])
    pred={}
    stats={}
    models={}
    for name,keys in COLS.items():
        def design(w,a):
            return hstack([w]+[SCALES[d]*a[:,ix[d]] for d in keys],format="csr")
        z=design(train_words,train)
        hold=design(words,test)
        clf,p,check=model(z,y[tr],hold)
        check["last_columns_norm"]=float(np.linalg.norm(clf.coef_[0,-(ix[keys[-1]].stop-ix[keys[-1]].start):]))
        models[name]=clf
        stats[name]=check
        pred[name]=p
        if name=="D":
            pred["E"]=clf.predict_proba(design(words,swap))[:,1]
            same=np.all(W==alt,axis=1)
            assert np.allclose(p[same],pred["E"][same])
    if save:joblib.dump(dict(tok=tok,scaling=scaling,models=models,ix=ix,cols=COLS,scales=SCALES),save,compress=3)
    assert sorted(pred)==sorted(ARMS)
    return pred,stats

def run(out,folder,inventory,mode,smoke=None):
    assert mode in ("smoke","full")
    config=data.read_json(checked(folder,"counts.json"))
    assert config["mode"]=="full"
    if mode=="full":
        chk=data.read_json(checked(smoke,"verified.json"))
        assert chk["code"]==data.digest(out/"code"/"predict_history.py") and chk["folder"]==folder
    meta=data.read_jsonl(checked(folder,"samples.jsonl"))
    raw=data.read_jsonl(checked(folder,"outcomes.jsonl"))
    ctrl=data.read_jsonl(checked(folder,"controls.jsonl"))
    items={r["q"]:r for r in data.read_jsonl(checked(inventory,"items.jsonl"))}
    for i,(r,c,w) in enumerate(zip(meta,ctrl,raw,strict=True)):
        assert i==r["index"]==c["index"]==w["index"] and all(r[k]==w[k] for k in ("student","pos","q"))
        assert r["fold"]>=0
    text=np.array([items[r["q"]]["body"] for r in meta],dtype=object)
    targets=np.array([z["y"] for z in raw])
    features=np.load(checked(folder,"features.npy"),allow_pickle=False)
    controls=np.asarray([z["v"] for z in ctrl])
    ix=columns(config["dims"])
    assert features.shape==(len(meta),6,ix["recent"].stop) and np.isfinite(features).all()
    sf,qf,month,student,topic,group,date=(np.array([r[k] for r in meta]) for k in
        ("student_fold","fold","month","student","q","cluster","date"))
    dump(out/"settings.json",dict(mode=mode,source=config,arms=COLS,scales=SCALES,months=MONTHS,seed=SEED,
        solver="logistic regression L2 C=1 lbfgs tol=1e-6",version=sklearn.__version__,api=0))
    pred={}
    diagnostics=[]
    manifests=[]
    start=time.monotonic()
    for m in MONTHS:
        for s in range(5):
            for k in range(5):
                te=np.flatnonzero((month==m)&(sf==s)&(qf==k))
                if not len(te):continue
                tr=np.flatnonzero((month<m)&(sf!=s)&(qf!=k))
                if mode=="smoke":
                    tr=tr[:128]
                    te=te[:16]
                assert len(tr)>0 and max(date[tr])<min(date[te])
                for d in (student,topic,group):assert not set(d[tr])&set(d[te])
                key=f"{m}_{s}_{k}"
                manifests.append(dict(key=key,train=tr.tolist(),test=te.tolist(),feature_variant=k+1))
                save=out/f"{key}.joblib" if mode=="smoke" or (s==0 and k==0) else None
                p,stats=trial(text,features,controls,ix,tr,te,k,targets,save)
                diagnostics.append(dict(key=key,train=len(tr),test=len(te),latest=max(date[tr]),earliest=min(date[te]),arms=stats))
                for j,t in enumerate(te):
                    assert int(t) not in pred
                    pred[int(t)]=dict(index=int(t),student=int(student[t]),q=str(topic[t]),key=key,
                        p={n:float(z[j]) for n,z in p.items()},donor=ctrl[t]["donor"],changed=ctrl[t]["changed"])
                if mode=="smoke":break
            if mode=="smoke":break
        print(m,"cells",len(diagnostics),"predictions",len(pred),"seconds",round(time.monotonic()-start,2))
        if mode=="smoke":break
    if mode=="full":assert sorted(pred)==np.flatnonzero(np.isin(month,MONTHS)).tolist()
    lines(out/"samples.jsonl",manifests)
    lines(out/"gradients.jsonl",diagnostics)
    lines(out/"predictions.jsonl",[pred[i] for i in sorted(pred)])
    dump(out/"verified.json",dict(mode=mode,folder=folder,n=len(pred),cells=len(diagnostics),
        code=data.digest(out/"code"/"predict_history.py"),gradients=data.digest(out/"gradients.jsonl")))
