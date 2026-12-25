from collections import Counter
import math
from statistics import mean
from ..dk_teacher128.compare import bootstrap

def at(m):
    # Order is true then false on the original card, followed by the same two IDs after swapping.
    a,b,c,d=m
    hits=[a>0,b<0,c<0,d>0]
    return dict(strict=int(all(hits)),correct=sum(hits),ties=m.count(0),
                same_id=int(a>c and d>b),ranked=int(a>b and d>c),
                agree=int(min(m)>0),reject=int(max(m)<0),shift=(a-c+d-b)/2)

def unpack(x,r,i):
    assert r["id"]==x["id"] and len(r["parts"])==2
    values={}
    for w,part in enumerate(r["parts"]):
        assert part["id"]==r["id"] and part["checked"]==(i==0)
        err=part["single_max_relative_difference"]
        assert (i==0 and 0<=err<.055) or (i>0 and err is None)
        use=slice(0,8) if w==0 else slice(8,None)
        seen=iter(part["results"])
        for g in ["orig","swap"]:
            for j,q in enumerate(x[g]["queries"][use]):
                u=next(seen)
                assert u["index"]==j and u["group"]==g and len(u["logp"])==len(q["target"])
                assert all(math.isfinite(v) and v<=0 for v in u["logp"])
                lp=math.fsum(u["logp"])
                assert math.isclose(math.exp(lp),u["p"],rel_tol=1.e-9)
                key=(g,q["style"],q["num"],q["answer"])
                assert key not in values
                values[key]=dict(tokens=q["target"],logp=lp,p=u["p"],parts=u["logp"])
        assert next(seen,None) is None
    assert len(values)==24
    by={}
    for style in ("verb","noun","field"):
        cases=[]
        for g in ("orig","swap"):
            for n in x["nums"]:
                a,b=[values[g,style,n,k] for k in ("yes","no")]
                total=a["p"]+b["p"]
                assert 0<total<=1.00001 and a["tokens"][0]!=b["tokens"][0]
                cases.append(dict(group=g,num=n,yes=a,no=b,mass=total,
                                  log_ratio=a["logp"]-b["logp"]))
        by[style]=dict(**at([m["log_ratio"] for m in cases]),
                       mass=mean(v["mass"] for v in cases),cases=cases)
    return dict(id=x["id"],qid=x["qid"],by=by)

def summarize(people,smoke):
    n=len(people)
    assert n==len({x["id"] for x in people})==(4 if smoke else 85)
    ids=[x["qid"] for x in people]
    rv={}
    for style in ("verb","noun","field"):
        a=[x["by"][style] for x in people]
        v={k:sum(y[k] for y in a) for k in ("strict","ranked","same_id","correct","ties","agree","reject")}
        v.update(n=n,questions=len(set(ids)),positions=n*4,
                 mass=mean(y["mass"] for y in a),shift=mean(y["shift"] for y in a))
        if not smoke:v.update(interval=bootstrap([y["strict"] for y in a],ids))
        rv[style]=v
    return rv
