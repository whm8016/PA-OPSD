"""One-at-a-time timing, item and state contrasts. Exploratory after the primary endpoint score."""
from collections import Counter
import numpy as np
from scipy.sparse import hstack
from . import BASE,SEED
from .common import public,checked,data,dump,lines,packet,TRAIN,FOLDS,fields
from .endpoint import one,variables,make_x,features,router,fit_pair,readout,audit,WEIGHT
from ..harness.experiment import summary

def variants(pub,c,h):
    x=one(pub,c,h)
    now=fields(c)
    for key,test in [("earlier",lambda f:f["date"]<now["date"]),("other",lambda f:f["qid"]!=now["qid"])]:
        old=[t for t in h if test(fields(t))]
        hist=list(packet.tb.offline.history_statistics(old,c).values())
        core,_,_=variables(dict(hist=hist,pool=[]),c,old)
        x["h_"+key]=[-1 if a is None else a for a in hist]
        x["c_"+key]=np.asarray(core).tolist()
        x["n_"+key]=len(old)
    return x

def trial(rows,y,tr,te):
    output={}
    stats={}
    q=np.array([r["q"] for r in rows])
    win=np.array([r["recent"] for r in rows])
    width=len(rows[0]["structure"])
    for scheme in ("original","earlier","other","strict"):
        text,h,c,extra,_=make_x(rows,scheme=="original")
        if scheme in ("earlier","other"):
            h,c=(np.array([r[prefix+scheme] for r in rows]) for prefix in ("h_","c_"))
        views,transform=features((text,h,c,extra,win),tr)
        base=views[0]
        tree=router.fit_tree(c[tr][:,[0,1,6,3,4,5]],y[tr],2,16)
        arms={scheme:base}
        if scheme=="original":
            scaled=transform[1][2].transform(extra)*WEIGHT
            for part,n in (("B",width),("C",width+6),("D",scaled.shape[1])):
                arms["original_"+part]=hstack([base,scaled[:,:n]],format="csr")
        if scheme in ("original","strict"):
            arms[scheme+"_window"]=hstack([base,WEIGHT*transform[1][3].transform(win)],format="csr")
        for name,z in arms.items():
            clf,_=fit_pair(z,y,q,tr,0)
            output[name]=readout(tree,c[te],clf.predict(z[te]))
            stats[name]=audit(clf,z,tr,y,base.shape[1])
    return [dict(index=int(i),id=rows[i]["id"],q=rows[i]["q"],ties=199-rows[i]["n_earlier"],
             repeat=199-rows[i]["n_other"],**{k:v[j] for k,v in output.items()}) for j,i in enumerate(te)],stats

def run(out,primary,mode,smoke=None):
    assert mode in ("smoke","full")
    settings=dict(plan=data.digest(BASE/"补充对照.md"),primary=primary,source=data.digest(TRAIN),folds=data.digest(FOLDS),
                  code=data.digest(out/"code"/"boundary.py"),extra_weight=WEIGHT,api=0)
    dump(out/"settings.json",settings)
    if mode=="full":
        assert settings==data.read_json(checked(smoke,"settings.json"))
        assert all(x["norm"]>0 for x in data.read_json(checked(smoke,"gradients.json"))[0].values())
    folds=data.read_json(FOLDS)["folds"]
    y=np.array([data.assistant_target(x)["diagnosis"] for x in data.read_jsonl(TRAIN)])
    samples=public(mode=="full")
    rows=[variants(*p) for p in samples]
    if mode=="smoke":
        tr,te=folds[0]
        tr=np.hstack([np.array(tr)[y[tr]==label][:4] for label in np.unique(y)])
        p,g=trial(rows,y,tr,np.array(te[:16]))
        dump(out/"gradients.json",[g])
        lines(out/"samples.jsonl",p)
        dump(out/"split.json",dict(train=tr.tolist(),test=te[:16]))
        print("smoke",len(p),len(g))
        return
    samples=[]
    stats=[]
    for tr,te in folds+[[list(range(420)),list(range(420,700))]]:
        assert not {rows[i]["q"] for i in tr}&{rows[i]["q"] for i in te}
        assert not {rows[i]["id"].split("||")[0] for i in tr}&{rows[i]["id"].split("||")[0] for i in te}
        p,g=trial(rows,y,np.array(tr),np.array(te))
        samples.extend(p)
        stats.append(g)
    samples.sort(key=lambda r:r["index"])
    lines(out/"predictions.jsonl",samples)
    dump(out/"gradients.json",stats)
    old=data.read_jsonl(checked(primary,"paired.jsonl"))
    for i,(r,s) in enumerate(zip(samples,old,strict=True)):
        assert i==r["index"]==s["index"] and r["id"]==s["id"]
        assert r["original"]==s["original"] and r["strict"]==s["A"]
        r.update(gold=s["gold"])
    lines(out/"paired.jsonl",samples)
    metrics={}
    for key,z in (("oof",samples[:420]),("stage",samples[420:560]),("dev",samples[560:])):
        results={}
        for arm in stats[0]:
            v=summary([r["gold"] for r in z],[r[arm] for r in z])
            for c in v["classes"].values():
                c["recall"]=c["correct"]/c["support"] if c["support"] else None
            results[arm]=v
        comparisons={}
        for a,b in (("earlier","original"),("other","original"),("strict","earlier"),
                    ("original_B","original"),("original_C","original_B"),("original_D","original_C"),
                    ("original_D","original"),("strict_window","strict"),("original_window","original")):
            dif=Counter(int(r[a]==r["gold"])-int(r[b]==r["gold"]) for r in z)
            keys,inv=np.unique([r["q"] for r in z],return_inverse=True)
            agg=np.zeros((len(keys),2))
            np.add.at(agg,inv,[(int(r[a]==r["gold"])-int(r[b]==r["gold"]),1) for r in z])
            sims=np.random.default_rng(SEED).multinomial(len(keys),np.full(len(keys),1/len(keys)),10000)@agg
            comparisons[a+"-"+b]=dict(win=dif[1],loss=dif[-1],changed=sum(r[a]!=r[b] for r in z),
                ci=np.quantile(sims[:,0]/sims[:,1],[.025,.975]).tolist())
        groups={}
        for flag in (True,False):
            zz=[r for r in z if bool(r["ties"])==flag]
            groups["ties" if flag else "no_ties"]=dict(n=len(zz),**{k:sum(x["gold"]==x[k] for x in zz) for k in stats[0]})
        metrics[key]=dict(n=len(z),ties=sum(r["ties"] for r in z),repeats=sum(r["repeat"] for r in z),
            scores=results,contrasts=comparisons,groups=groups)
        print(key,{k:(v["correct"],round(v["macro_f1"],5)) for k,v in results.items()})
    dump(out/"results.json",metrics)
