"""Monthly forecasts of the next unseen cluster after an error. CPU only."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import hashlib,json,shutil,sys,traceback
import numpy as np
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from pilot import SRC,ROOT,save,dump,pairs

BASE=ROOT/"error_followup_20261218_r1"
NAMES=["opportunity","total","tag","local","other","rotate"]
MONTHS=[f"2021-0{i}" for i in range(1,6)]
def read(p):
    return [json.loads(s) for s in p.read_text("utf8").splitlines()]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def panel(extra):
    fs=["inventory01"]+(["replica01"] if extra else [])
    h,people,lab=([a for f in fs for a in read(SRC/f/(k+".jsonl"))] for k in ("events","samples","labels"))
    y={a["i"]:a["y"] for a in lab}
    items={a["q"]:a for a in read(SRC/fs[-1]/"items.jsonl")}
    assert len(h)==len(y)==199*len(people)
    assert all(a["i"]==j for j,a in enumerate(h))
    rows=[]
    for u,g in groupby(h,lambda r:r["u"]):
        seq=list(g)
        assert len(seq)==199 and all(x["t"]<=z["t"] for x,z in zip(seq,seq[1:]))
        for pre in ([True,False] if u<=420 else [False]):
            select={a["i"]:dict(p={k:0 for k in ("P2","Tot","L")}) for a in seq
                    if a["first"] and (a["t"][:7]<MONTHS[0] if pre else a["t"][:7] in MONTHS)}
            log={}
            pairs(seq,items,y,select,log)
            for a in log.values():
                a.pop("risk")
                rows.append(a)
    base=read(BASE/"pilot01/samples.jsonl")
    assert [{k:v for k,v in a.items() if k!="risk"} for a in base]==[r for r in rows if r["u"]<=420 and r["t"][:7] in MONTHS]
    return h,items,rows

def metrics(pred):
    grouped=defaultdict(list)
    for a in pred:grouped[a["u"]].append(a)
    auc=[];loss=[];brier=[];n=0
    for g in grouped.values():
        y=np.array([a["missed"] for a in g],bool)
        p=np.array([[a["p"][m] for m in NAMES] for a in g])
        loss.append(-np.log(np.where(y[:,None],p,1-p)).mean(0))
        brier.append(((p-y[:,None])**2).mean(0))
        if y.any() and not y.all():
            d=p[y,None,:]-p[None,~y,:]
            n+=len(d)*d.shape[1]
            auc.append(((d>0)+.5*(d==0)).mean((0,1)))
    def report(arr):
        z=np.asarray(arr)
        z=np.column_stack((z,z[:,3,None]-z[:,[1,2,4,5]]))
        w=np.random.default_rng(1218).multinomial(len(z),np.full(len(z),1/len(z)),size=10000)/len(z)
        a,b=np.quantile(w@z,[.025,.975],axis=0)
        return {k:[v,l,h] for k,v,l,h in zip(NAMES+["local-"+k for k in ("total","tag","other","rotate")],z.mean(0),a,b)}
    return dict(n=len(pred),users=len(grouped),mixed_users=len(auc),pairs=n,errors=sum(r["missed"] for r in pred),
                swapped=sum(r["swapped"] for r in pred),rotated=sum(r["rotated"] for r in pred),
                auc=report(auc),logloss=report(loss),brier=report(brier))

def run(out,mode):
    extra=mode=="external"
    folder=SRC/("external01" if extra else "stream01")
    cols=json.loads((folder/"settings.json").read_text("utf8"))["cols"]
    assert cols[12]=="total_acc" and cols[19]=="success" and cols[24]=="q_n" and cols[40]=="top_support" and cols[52]=="top_r" and cols[64]=="exact_support"
    groups=[[ *range(12),*range(24,32),34,35,*range(40,52)],
            [*range(19),*range(24,52)],list(range(52)),list(range(64))]
    splits=read(folder/"samples.jsonl")
    if mode=="smoke":splits=splits[:1]
    manifest=dict(mode=mode,seed=1218,api=0,C=.05,
        columns={m:[cols[i] for i in g] for m,g in zip(NAMES[:4],groups)},
        inputs={str(p.relative_to(ROOT)):sha(p) for p in [folder/"settings.json",folder/"samples.jsonl",
        BASE/"学生状态与正文检验约定.md",BASE/"pilot01/samples.jsonl"]+
        [folder/f"fold{s['fold']}.npz" for s in splits]+[SRC/f/(k+".jsonl") for f in (["inventory01","replica01"] if extra else ["inventory01"]) for k in ("events","items","labels","samples")]},
        scripts={f:sha(Path(__file__).with_name(f)) for f in ("direct.py","pilot.py")})
    save(out/"config.json",manifest)
    h,items,rows=panel(extra)
    dump(out/"samples.jsonl",rows)
    labeled=[a for a in rows if "missed" in a]
    pred=[];checks=[]
    for s in splits:
        tr=set(s["train"]);te=set(s["held"])
        assert not tr&te and max(tr)<=420
        fold=s["fold"]
        with np.load(folder/f"fold{fold}.npz") as w:
            F,D,R,who,src=[w[k] for k in ("features","swap","rotate","donor","source")]
        for month in MONTHS[:1] if mode=="smoke" else MONTHS:
            a=[r for r in labeled if r["u"] in tr and r["next_t"][:7]<month]
            b=[r for r in labeled if r["u"] in te and r["t"][:7]==month]
            assert a and b and max(r["next_t"] for r in a)<min(r["t"] for r in b)
            i,j=[np.array([r["i"] for r in z]) for z in (a,b)]
            assert all(h[k]["t"]<h[t]["t"] and h[k]["u"] in tr for t in np.r_[i,j] for k in src[t] if k>=0)
            assert all(h[who[t]]["t"]<h[t]["t"] and h[who[t]]["u"] in tr and h[who[t]]["q"]==h[t]["q"] for t in j if who[t]>=0)
            y=np.array([r["missed"] for r in a])
            cats=lambda z:[dict(major=items[r["q"]]["tags"][0],tag=r["tag"]) for r in z]
            dv=DictVectorizer(sparse=False)
            tx=dv.fit_transform(cats(a));tz=dv.transform(cats(b))
            sc=StandardScaler().fit(F[i,:64])
            X=sc.transform(F[i,:64]).clip(-5,5)
            Z=sc.transform(F[j,:64]).clip(-5,5)
            info=dict(fold=fold,month=month,n=len(i),test=len(j),last_label=max(r["next_t"] for r in a),
                first_test=min(r["t"] for r in b),train_ids=i.tolist(),test_ids=j.tolist(),fit={})
            probs={};weights=dict(mean=sc.mean_,scale=sc.scale_,onehot=dv.get_feature_names_out().astype(str))
            for m,g in zip(NAMES,groups):
                train=np.column_stack((X[:,g],tx))
                model=LogisticRegression(C=.05,tol=1e-8,max_iter=600).fit(train,y)
                z=np.column_stack((Z[:,g],tz))
                probs[m]=model.predict_proba(z)[:,1]
                err=expit(train@model.coef_[0]+model.intercept_[0])-y
                grad=max(abs(err.sum()),np.max(abs(train.T@err+model.coef_[0]/.05)))/len(i)
                check=abs(expit(z@model.coef_[0]+model.intercept_[0])-probs[m]).max()
                assert grad<1.e-5 and check<1.e-10 and np.linalg.norm(model.coef_)>0 and model.n_iter_[0]<600
                info["fit"][m]=dict(n_iter=int(model.n_iter_[0]),coef_norm=float(np.linalg.norm(model.coef_)),gradient=float(grad),maxerr=float(check))
                weights[m]=np.r_[model.intercept_,model.coef_[0]]
            np.savez_compressed(out/f"{fold}_{month}.npz",**weights)
            for m,V in (("other",D),("rotate",R)):
                alt=z.copy()
                alt[:,52:64]=((V[j,:12]-sc.mean_[52:64])/sc.scale_[52:64]).clip(-5,5)
                probs[m]=model.predict_proba(alt)[:,1]
            for k,(r,t) in enumerate(zip(b,j)):
                pred.append(dict(r,fold=fold,donor=int(who[t]),swapped=bool((D[t,:12]!=F[t,52:64]).any()),
                    rotated=bool((R[t,:12]!=F[t,52:64]).any()),p={m:float(x[k]) for m,x in probs.items()}))
            checks.append(info)
            print(fold,month,len(i),len(j),flush=True)
    dump(out/"checks.jsonl",checks)
    dump(out/"predictions.jsonl",pred)
    if mode!="smoke":
        expected={r["i"] for r in labeled if (r["u"]>420)==extra and r["t"][:7] in MONTHS}
        assert len(pred)==len(expected) and {r["i"] for r in pred}==expected
    sub={"stage":[r for r in pred if r["u"]<=560],"dev":[r for r in pred if r["u"]>560]} if extra else {mode:pred}
    for k,g in sub.items():
        st=metrics(g)
        save(out/(k+".json"),st)
        print(k,st["n"],st["mixed_users"],st["auc"]["local"],st["auc"]["local-total"])

if __name__=="__main__":
    mode,name=sys.argv[1:]
    assert mode in ("smoke","train","external") and name.isidentifier() and __debug__
    out=BASE/name
    out.mkdir(exist_ok=False)
    for f in ("direct.py","pilot.py"):shutil.copyfile(Path(__file__).with_name(f),out/f)
    save(out/"status.json",dict(status="running"))
    try:
        import contextlib
        with (out/"run.log").open("w",encoding="utf8") as log,contextlib.redirect_stdout(log):
            run(out,mode)
    except Exception:
        (out/"failure.log").write_text(traceback.format_exc(),encoding="utf8")
        save(out/"status.json",dict(status="failed"))
        raise
    save(out/"status.json",dict(status="done"))
    print((out/"run.log").read_text("utf8")[-350:])
