import argparse, copy, json, math, os, shutil, sys, traceback
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from itertools import groupby

import sklearn
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax
from scipy.sparse import hstack
from .records import OUT, EXPECTED, first, inputs, replay, sha, teacher

ARMS="ABCDEFOI"
COMPARE=["BA","CB","DC","ED","IF","IO","IE"]
def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
def lines(path,rows):
    with path.open("x",encoding="utf8") as fp:
        for r in rows: fp.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
def train(people,out):
    test=list(z for p in people for z in replay(p) if "2021-01"<=z[0]["t"][:7]<="2021-05")
    predictions=[{k:v for k,v in e.items() if k in ("u","j","q","t","y","cluster","k")}|{"coded":bool(e["math"])} for e,_ in test]
    assert len({(r["u"],r["j"]) for r in predictions})==len(predictions)
    assert len({r["u"] for r in predictions})==128
    t_month=np.array([r["t"][:7] for r in predictions])
    t_user=np.array([r["u"]%4 for r in predictions])
    t_item=np.array([r["k"] for r in predictions])
    cells=[]
    for k in range(4):
        train=[z for p in people for z in replay(p,blocked=k) if z[0]["t"][:7]<"2021-05"]
        assert all(e["k"]!=k for e,_ in train)
        months=np.array([e["t"][:7] for e,_ in train])
        users=np.array([e["u"]%4 for e,_ in train])
        y=np.array([e["y"] for e,_ in train])
        # Fixed named columns. Never center, impute, or estimate frequencies from the test set.
        X=[]; Z=[]
        header=[]
        for idx in range(5):
            vec=DictVectorizer()
            X.append(vec.fit_transform([a[idx] for e,a in train]))
            Z.append(vec.transform([a[idx] for e,a in test]))
            header.extend(vec.get_feature_names_out().tolist())
        columns=np.cumsum([x.shape[1] for x in X])
        X=hstack(X,format="csr");Z=hstack(Z,format="csr")
        lines(out/f"rows{k}.jsonl",({key:e[key] for key in ["u","j","q","t","y","k","cluster"]} for e,a in train))
        save(out/f"columns{k}.json",header)
        for g in range(4):
            for mon in sorted(set(t_month)):
                ix=np.flatnonzero((users!=g)&(months<mon))
                iz=np.flatnonzero((t_user==g)&(t_month==mon)&(t_item==k))
                fit=X[ix];testx=Z[iz]
                active=np.flatnonzero(np.asarray(np.abs(fit).sum(axis=0)).ravel()>0)
                assert ix.size and iz.size
                track=dict(g=g,k=k,month=str(mon),fit=len(ix),test=len(iz),
                           latest_fit=max(train[i][0]["t"] for i in ix),earliest_test=min(predictions[i]["t"] for i in iz))
                assert track["latest_fit"]<track["earliest_test"]
                params={"fit":ix,"test":iz}
                for a,m in zip(ARMS,columns):
                    kept=active[active<m]
                    estimator=LogisticRegression(C=.5,max_iter=900,tol=1e-6,solver="lbfgs")
                    mat=fit[:,kept]
                    estimator.fit(mat,y[ix])
                    assert estimator.n_iter_.max()<estimator.max_iter
                    q=estimator.predict_proba(testx[:,kept])[:,1]
                    q=np.clip(q,1e-6,1-1e-6)
                    params[a+"_coef"]=np.r_[estimator.intercept_,estimator.coef_[0]]
                    params[a+"_cols"]=kept
                    track[a]=[int(estimator.n_iter_[0]),len(kept)]
                    for i,prob in zip(iz,q):
                        assert a not in predictions[i]
                        predictions[i][a]=float(prob)
                cells.append(track)
                np.savez_compressed(out/f"m_{k}_{g}_{mon}.npz",**params)
                print(json.dumps(track),flush=True)
    assert len(cells)==80
    save(out/"cells.json",cells)
    return predictions

def mix(rows):
    for u,h in groupby(rows,lambda e:e["u"]):
        scores=np.zeros(3)
        one=np.zeros(3)
        seen=0
        for t,grp in groupby(h,lambda x:x["t"]):
            batch=list(grp)
            pred=np.array([[z["B"],z["C"],z["E"]] for z in batch])
            weights=softmax(scores)
            for x,p in zip(batch,pred):
                x.update(F=float(p.mean()),O=float(p@softmax(one)),I=float(p@weights),
                         past=seen,weights=weights.tolist())
            y=np.array([r["y"] for r in batch])[:,None]
            scores+=np.log(np.where(y,pred,1-pred)).mean(axis=0)
            if not seen:one=scores.copy()
            seen+=1
    return rows

def score(rows):
    y=np.array([r["y"] for r in rows])[:,None]
    P=np.array([[r[a] for a in ARMS] for r in rows])
    ll=-np.log(np.where(y,P,1-P))
    br=(y-P)**2
    u=np.array([x["u"] for x in rows])
    labels,c=np.unique([r["cluster"] for r in rows],return_inverse=True)
    assert set(u)==set(range(128))
    def avg(x):
        acc=np.zeros((128,x.shape[1]))
        np.add.at(acc,u,x)
        return (acc/np.bincount(u)[:,None]).mean(axis=0)
    loss=avg(ll)
    brier=avg(br)
    allpairs=[]
    n_pairs=0
    for _,grp in groupby(rows,lambda z:z["u"]):
        pairs=[]
        for _,batch in groupby(grp,lambda z:z["t"]):
            b=list(batch)
            pos=np.array([[z[a] for a in ARMS] for z in b if z["y"]])
            neg=np.array([[z[a] for a in ARMS] for z in b if not z["y"]])
            if pos.size and neg.size:
                delta=(pos[:,None,:]-neg[None,:,:]).reshape(-1,len(ARMS))
                pairs.append((delta>0)+.5*(delta==0)); n_pairs+=len(delta)
        if pairs:allpairs.append(np.vstack(pairs).mean(axis=0))
    rank=np.array(allpairs).mean(axis=0)
    stats=dict(n=len(rows),users=len(set(u)),clusters=len(labels),batches=len({(z["u"],z["t"]) for z in rows}),
        correct=int(y.sum()),pairs=n_pairs,pair_users=len(allpairs),
        groups={a:dict(ll=loss[i],brier=brier[i],within=rank[i]) for i,a in enumerate(ARMS)})
    diffs=np.stack([ll[:,ARMS.index(a)]-ll[:,ARMS.index(b)] for a,b in COMPARE],axis=1)
    rng=np.random.default_rng(42)
    reps=[]
    for j in range(100):
        uc=rng.multinomial(128,[1/128]*128,size=50)
        qc=rng.multinomial(len(labels),np.full(len(labels),1/len(labels)),size=50)
        q=qc[:,c]
        denominator=np.add.reduceat(q,np.flatnonzero(np.r_[True,u[1:]!=u[:-1]]),axis=1)
        s=uc*(denominator>0)
        w=s/np.maximum(denominator,1)
        reps.append((w[:,u]*q)@diffs/s.sum(axis=1,keepdims=True))
    rep=np.vstack(reps)
    results={}
    for col,ab in enumerate(COMPARE):
        a,b=map(ARMS.index,ab)
        lo,hi=np.quantile(rep[:,col],[.0035,.9965])
        results[ab]=dict(diff=loss[a]-loss[b],dbr=brier[a]-brier[b],interval=[lo,hi],pass_gate=bool(hi<0 and brier[a]<=brier[b]))
    stats["compared"]=results
    allow={}
    good=True
    for key in COMPARE[:4]:
        good=good and results[key]["pass_gate"]
        allow[key[0]]=good
    allow["I"]=all(results[ab]["pass_gate"] for ab in COMPARE[-3:])
    stats["admit"]=allow
    grp={}
    for name,pick in dict(after_first=[r["past"]>0 for r in rows],early=[r["past"]<5 for r in rows],
            middle=[5<=r["past"]<20 for r in rows],late=[r["past"]>=20 for r in rows],
            reviewed=[r["coded"] for r in rows],unreviewed=[not r["coded"] for r in rows]).items():
        take=np.array(pick)
        people=np.unique(u[take])
        if len(people):
            arr=np.mean([ll[take&(u==p)].mean(axis=0) for p in people],axis=0)
            grp[name]=dict(n=int(take.sum()),users=len(people),ll=dict(zip(ARMS,arr)))
    stats["subgroups"]=grp
    return stats,rep

def main():
    name=argparse.ArgumentParser()
    name.add_argument("tag")
    args=name.parse_args()
    assert args.tag.isidentifier() and __debug__
    out=OUT/args.tag
    out.mkdir()
    save(out/"status.json",{"state":"running","start":str(datetime.now())})
    try:
        with (out/"run.log").open("x",encoding="utf8") as log:
            import contextlib
            with contextlib.redirect_stdout(log), threadpool_limits(limits=1):
                src=out/"code";src.mkdir()
                for f in Path(__file__).parent.glob("*.py"):shutil.copy2(f,src)
                shutil.copy2(OUT/"预案.md",src)
                save(out/"config.json",dict(command=sys.argv,sklearn=sklearn.__version__,numpy=np.__version__,python=sys.version,
                      files={str(k):v for k,v in EXPECTED.items()},plan=sha(OUT/"预案.md"),seed=42,api=0,gpu=0))
                people=inputs()
                lines(out/"samples.jsonl",(dict(u=p["u"],sample_id=p["sample_id"],cutoff=p["cur"]["t"],count=len(p["h"])) for p in people))
                rows=mix(train(people,out))
                lines(out/"forecasts.jsonl",rows)
                stats,rep=score(rows)
                save(out/"summary.json",stats)
                np.save(out/"resamples.npy",rep)
                cards,trace=zip(*(teacher(p,stats["admit"]) for p in people))
                assert len(cards)==128
                lines(out/"teacher.jsonl",cards)
                lines(out/"trace.jsonl",trace)
    except BaseException:
        save(out/"status.json",dict(state="failed",error=traceback.format_exc(),at=str(datetime.now())))
        raise
    save(out/"status.json",dict(state="done",end=str(datetime.now()),
        sha256={str(f.relative_to(out)):sha(f) for f in out.rglob("*") if f.is_file() and f.name!="status.json"}))
if __name__=="__main__":
    main()
