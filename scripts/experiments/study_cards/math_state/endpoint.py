"""Public-only endpoint extraction and fixed-fold four-class routing."""
import copy
import numpy as np
import joblib
import sklearn
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
from .common import checked, public, data, src, lines, dump, FOLDS, TRAIN, classifier, root, packet
from .state import build, event, valid, encode, select_donor, swap
from ..harness.paired_fit import design, features, fit_pair, router, readout
from ..harness.learn import variables

NAMES=("original","A","B","C","D","E")
WEIGHT=.1
def one(p,cur,h):
    # Exactly reproduce the previously deployed prefix before changing the timing rule.
    original=packet.tb.offline.history_statistics(h,cur)
    text,hist,core,_,_=design(dict(hist=list(original.values()),pool=[]),p)
    seq=[event(raw,i) for i,raw in enumerate(h,1)]
    now=event(cur,len(h)+1,hidden=True)
    old=valid(now,seq)
    z=build(now,old,check=True)
    strict,_,_=variables(dict(hist=z["hist"],pool=[]),now.raw,[x.raw for x in old])
    return dict(id=p["sample_id"],q=now.q,date=now.date.isoformat(),text=text,
                h0=hist.tolist(),c0=core.tolist(),core=np.asarray(strict).tolist(),
                omitted=len(h)-len(old),**z)

def prepare(out,freeze):
    lock=data.read_json(checked(freeze,"lock.json"))
    for module,digest in lock["codes"].items():assert data.digest(out/"code"/(module+".py"))==digest
    samples=public(True)
    records=[]
    for i,(p,c,h) in enumerate(samples):
        x=one(p,c,h)
        if i%25==0:
            # A current outcome is not a feature. For the strict arms, ties must be inert.
            h2=[s if event(s,j).date.isoformat()<x["date"] else s.replace("结果: 正确","结果: 临时").replace(
                    "结果: 错误","结果: 正确").replace("结果: 临时","结果: 错误") for j,s in enumerate(h)]
            p2=copy.deepcopy(p)
            msg=p2["messages"][1]["content"]
            for original,mutated in zip(h,h2,strict=True):
                if original!=mutated:msg=msg.replace(original,mutated)
            p2["messages"][1]["content"]=msg.replace(c,c.replace("结果: 错误","结果: 正确"))
            c2,h3=packet.tb.cc.unpack(p2)
            assert h2==h3 and c2==c.replace("结果: 错误","结果: 正确")
            z=one(p2,c2,h3)
            assert all(x[k]==z[k] for k in x if k not in ("h0","c0"))
        records.append(x)
    for a,b in ((records[:420],records[420:560]),(records[:420],records[560:]),(records[420:560],records[560:])):
        assert not {r["q"] for r in a}&{r["q"] for r in b}
        assert not {r["id"].split("||")[0] for r in a}&{r["id"].split("||")[0] for r in b}
    lines(out/"public.jsonl",records)
    stats=[]
    for z in (records[:420],records[420:560],records[560:]):
        stats.append(dict(n=len(z),items=len({r["q"] for r in z}),omitted=sum(r["omitted"] for r in z),
            has_removed=sum(r["omitted"]>0 for r in z),has_current=sum(any(r["structure"][:4]) for r in z),
            has_prior=sum(bool(r["detail"]) for r in z)))
    dump(out/"stats.json",dict(groups=stats,api=0,source=data.digest(TRAIN),folds=data.digest(FOLDS)))
    print(stats)

def make_x(rows,original):
    attrs=("text","h0","c0") if original else ("text","hist","core")
    text,h,c=(np.array([r[k] for r in rows]) for k in attrs)
    all_extra=np.array([r["structure"]+r["counts"]+r["smooth"] for r in rows])
    return text,h,c,all_extra,all_extra

def nuisance(rows,held):
    # Donors are other individuals from the same evaluation partition, using only earlier public evidence.
    donors={}
    extra=[]
    for i in held:
        x=rows[i]
        available=[dict(student=int(j),date=rows[j]["date"],runs=rows[j]["runs"]) for j in held
                   if x["q"]==rows[j]["q"] and x["date"]>rows[j]["date"]]
        d=select_donor(available,x["runs"],int(i))
        v=swap(x["runs"],d["runs"]) if d else x["runs"]
        c,s=encode(v)
        donors[int(i)]=dict(donor=d["student"] if d else None,changed=c!=x["counts"] or s!=x["smooth"])
        extra.append(x["structure"]+c+s)
    return np.array(extra),donors

def audit(model,z,train,y,base_size):
    target=np.searchsorted(model.classes_,y[train])
    assert len(model.classes_)==4
    wt=len(train)/(4*np.bincount(target)[target])
    def grad(p,w):
        residual=(p-np.eye(4)[target])*wt[:,None]
        g=(z[train].T@residual).T+w/model.C
        return float(np.linalg.norm(np.c_[g,residual.sum(0)])/wt.sum())
    a=grad(np.full((len(train),4),.25),0.)
    b=grad(model.predict_proba(z[train]),model.coef_)
    assert a>b and np.isfinite(b) and max(model.n_iter_)<model.max_iter
    assert np.allclose(model.predict_proba(z),softmax(z@model.coef_.T+model.intercept_,axis=1))
    return dict(initial=a,final=b,iterations=int(max(model.n_iter_)),norm=float(np.linalg.norm(model.coef_)),
                added_norm=float(np.linalg.norm(model.coef_[:,base_size:])))

def trial(rows,y,train,held,save=None):
    items=np.array([s["q"] for s in rows])
    extra,donors=nuisance(rows,held)
    models={}
    checks={}
    out={}
    for original in (True,False):
        X=make_x(rows,original)
        vs,transform=features(X,train)
        core=X[2]
        tree=router.fit_tree(core[train][:,[0,1,6,3,4,5]],y[train],2,16)
        bundle=dict(tree=tree,models={},transform=transform)
        models["original" if original else "strict"]=bundle
        basic=vs[0]
        width=len(rows[0]["structure"])
        cols={"original":0} if original else {"A":0,"B":width,"C":width+len(rows[0]["counts"]),"D":X[3].shape[1]}
        scaled=transform[1][2].transform(X[3])
        for key,end in cols.items():
            z=basic if not end else hstack([basic,WEIGHT*scaled[:,:end]],format="csr")
            clf,_=fit_pair(z,y,items,train,0)
            checks[key]=audit(clf,z,train,y,basic.shape[1])
            out[key]=readout(tree,core[held],clf.predict(z[held]))
            bundle["models"][key]=(clf,end)
        if not original:
            error=hstack([basic[held],WEIGHT*transform[1][2].transform(extra)],format="csr")
            out["E"]=readout(tree,core[held],bundle["models"]["D"][0].predict(error))
            assert all(r["changed"] or a==b for r,a,b in zip(donors.values(),out["D"],out["E"],strict=True))
    if save:joblib.dump(models,save)
    preds=[dict(index=int(i),id=rows[i]["id"],q=rows[i]["q"],**{k:out[k][j] for k in NAMES},**donors[int(i)]) for j,i in enumerate(held)]
    return preds,checks

def fit(out,folder,mode,smoke=None):
    assert mode in ("smoke","full")
    rows=data.read_jsonl(checked(folder,"public.jsonl"))
    gold=data.read_jsonl(TRAIN)
    archive=data.read_jsonl(classifier/"oof420.jsonl")
    assert len(rows)==700 and len(gold)==len(archive)==420
    assert [r["id"] for r in rows[:420]]==[x["sample_id"] for x in gold]==[x["id"] for x in archive]
    y=np.array([data.assistant_target(x)["diagnosis"] for x in gold])
    assert y.tolist()==[r["gold"] for r in archive]
    folds=data.read_json(FOLDS)["folds"]
    assert len(folds)==5 and sorted(i for tr,te in folds for i in te)==list(range(420))
    binding=dict(prep=folder,source=data.digest(checked(folder,"public.jsonl")),weight=WEIGHT,folds=folds,
        code=data.digest(out/"code"/"endpoint.py"),fit_pair=data.digest(out.parents[3]/"scripts/experiments/study_cards/harness/paired_fit.py"),
        sklearn=sklearn.__version__,api=0)
    dump(out/"settings.json",binding)
    if mode=="smoke":
        tr,te=folds[0]
        take=np.hstack([np.array(tr)[y[tr]==label][:4] for label in np.unique(y)])
        p,g=trial(rows[:420],y,take,np.array(te[:16]))
        lines(out/"samples.jsonl",p)
        dump(out/"smoke.json",dict(train=take.tolist(),test=te[:16],gradients=g))
        print(g)
        return
    assert binding==data.read_json(checked(smoke,"settings.json"))
    assert all(m["norm"]>0 for m in data.read_json(checked(smoke,"smoke.json"))["gradients"].values())
    oof=[]
    stats=[]
    for tr,te in folds:
        assert sorted(tr+te)==list(range(420))
        assert not any(data.overlaps([gold[i] for i in tr],[gold[j] for j in te]).values())
        p,g=trial(rows[:420],y,np.array(tr),np.array(te))
        stats.append(g)
        oof.extend(p)
    oof.sort(key=lambda x:x["index"])
    assert [r["original"] for r in oof]==[x["base0"] for x in archive]
    lines(out/"oof.jsonl",oof)
    test,g=trial(rows,y,np.arange(420),np.arange(420,700),out/"model.joblib")
    # Public predictions are saved before any stage or dev target access.
    lines(out/"blind.jsonl",test)
    dump(out/"gradients.json",dict(oof=stats,fit=g))
    prev=data.read_jsonl(root/"harness_release_20261216_r2/public.jsonl")
    assert [(r["id"],r["original"]) for r in test]==[(x["id"],x["prefix_candidate"]) for x in prev]
    print("unmodified baseline identical",len(oof)+len(test))
    print("changed vs A", {k:sum(x[k]!=x["A"] for x in test) for k in NAMES})

def run(out,mode,*args):
    if mode=="prepare":prepare(out,*args)
    elif mode=="fit":fit(out,*args)
    else:raise ValueError(mode)
