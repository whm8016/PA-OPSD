"""Paired, local comparisons. Raw probability changes are in percentage points."""
from collections import Counter
import math
from statistics import mean
import numpy as np
from . import ARMS, LOSSES

PAIRS=(("joint","public"),("math","neutral"),("dk","joint"),("own","joint"),("dk","own"),
       ("dk_hide","dk"),("own_hide","own"),("dk_hide","joint"),("own_hide","joint"),
       ("clue","generic"),("clue","joint"),("generic","joint"))
ROLE={"wrong":-1,"right":1,"none":0,"image":0}


def paired(values, clusters):
    diff=np.asarray(values,dtype=np.float64)
    assert len(diff)==len(clusters)>0 and np.isfinite(diff).all()
    names,c=np.unique(np.asarray(clusters),return_inverse=True)
    idx=np.random.default_rng(42).integers(0,len(names),size=(5000,len(names)))
    boot=np.bincount(c,weights=diff)[idx].sum(axis=1)/np.bincount(c)[idx].sum(axis=1)
    return dict(n=len(values),clusters=len(names),pp=float(diff.mean()),down=int((diff<-1e-6).sum()),
                up=int((diff>1e-6).sum()),flat=int((np.abs(diff)<=1e-6).sum()),
                ci=np.quantile(boot,[.025,.975]).tolist())


def agreement(record,datum):
    assert record["id"]==datum["id"] and record["index"]==datum["index"]
    assert record["locations"]==datum["locations"]
    assert record["target"]==[datum["seq"][i] for i in record["locations"]]
    table={k:datum[k] for k in ("id","index","q","cluster","kind","label","strict","in_first","in_op","own","dk")}
    table["n"]=len(record["locations"])
    table["scores"]={}
    assert list(record["values"])==list(ARMS)
    for arm in ARMS:
        v=record["values"][arm]
        source=v["source"]
        assert datum["prompts"][arm]==datum["prompts"][source]
        v=record["values"][source]
        assert len(v["logp"])==len(datum["seq"]) and abs(v["mean_log"]-mean(v["logp"]))<2e-5
        assert all(math.isfinite(vv) and vv<=1e-6 for vv in v["logp"])
        if not record["locations"]:
            assert "position" not in v
            table["scores"][arm]=None
            continue
        g=v["position"]
        assert list(g["gradient"])==list(LOSSES)
        assert all(abs(v["logp"][i]-z)<.00003 for z,i in zip(g["teacher"],record["locations"],strict=True))
        assert all(abs(record["values"]["public"]["logp"][i]-z)<.00003 for z,i in zip(g["student"],record["locations"],strict=True))
        assert all(0<=z<=math.log(152064)+1e-4 for z in g["entropy"])
        if record["index"]<4:
            assert set(g["checked"])==set(LOSSES) and max(g["checked"].values())<.00002
        item=dict(p=math.exp(sum(g["teacher"])),logp=sum(g["teacher"]),
                  high_entropy=sum(v>.8 for v in g["entropy"]))
        for mode,h in g["gradient"].items():
            d=h["joint_direction"]
            assert math.isfinite(d) and abs(math.fsum(h["logp_direction"])-d)<.00001
            item[mode]=d
            if mode=="forward":
                for a,s,t in zip(h["observed"],g["student"],g["teacher"],strict=True):
                    assert abs(a-(math.exp(t)-math.exp(s)))<.00001
            if arm=="public" and mode!="entropy":
                assert abs(d)<.000002
        table["scores"][arm]=item
    return table


def results(data):
    assert len(data)==128 and len({x["id"] for x in data})==128
    masks=dict(all_signed=data,wrong=[x for x in data if x["label"]=="wrong"],
               right=[x for x in data if x["label"]=="right"],
               wrong_strict=[x for x in data if x["label"]=="wrong" and x["strict"]],
               right_strict=[x for x in data if x["label"]=="right" and x["strict"]])
    assert [len(v) for v in masks.values()]==[128,37,73,20,72]
    meta=dict(counts=dict(Counter(x["label"] for x in data)),groups={})
    for name,ls in masks.items():
        signed=name=="all_signed"
        cs=[x["cluster"] for x in ls]
        pair={}
        for a,b in PAIRS:
            diff=[]
            for x in ls:
                r=ROLE[x["label"]] if signed else 1
                s=x["scores"]
                diff.append(100*r*(s[a]["p"]-s[b]["p"]) if r else 0)
            pair[a+"-"+b]=paired(diff,cs)
        stat={}
        for a in ARMS:
            v=[x for x in ls if ROLE[x["label"]]]
            direction={}
            for o in LOSSES:
                d=[x["scores"][a][o]*(ROLE[x["label"]] if signed else 1) for x in v]
                direction[o]=dict(down=sum(y<-1e-6 for y in d),up=sum(y>1e-6 for y in d),
                      flat=sum(abs(y)<=1e-6 for y in d),delta_mean=mean(d),
                      disagree_fkl=sum(abs(x["scores"][a][o])>1e-6 and abs(x["scores"][a]["forward"])>1e-6
                         and x["scores"][a][o]*x["scores"][a]["forward"]<0 for x in v))
            stat[a]=dict(gradient=direction,n=len(v),probability=mean(x["scores"][a]["p"] for x in v),
                         high_entropy=sum(bool(x["scores"][a]["high_entropy"]) for x in v))
        meta["groups"][name]=dict(contrasts=pair,by_arm=stat,n=len(ls),
            coverage={key:sum(x[key] for x in ls) for key in ("dk","own","in_first","in_op")})
    return meta
