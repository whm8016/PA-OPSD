"""Post-hoc readout of fixed swapped-label probes, with no further model calls."""
from pathlib import Path
from statistics import mean
import math
import re
import sys
from . import dump,rows,lines,read,sha,hidden
from ..tutor_transfer20.compare import ROOT,add_arm,panel,bootstrap,PAIRS

PLAN=ROOT/"换标后相对排序.md"

def odds(p):
    assert 0<p['yes']<=1 and 0<p['no']<=1 and p["yes"]+p["no"]<=1.000001
    return math.log(p["yes"])-math.log(p["no"])

def metrics(pairs):
    assert len(pairs)==4
    u,v,s,t=map(odds,pairs)
    out=dict(margins=[u,v,s,t],same_id_shift=((u-s)+(t-v))/2,
             same_id_correct=int(u>s and t>v),strict=int(u>0>v and t>0>s),
             all_positive=int(min(u,v,s,t)>0),all_negative=int(max(u,v,s,t)<0))
    for name,fn in (("odds",odds),("yes",lambda p:p["yes"]),("minus_no",lambda p:-p["no"])):
        a,b,c,d=map(fn,pairs)
        out[name+"_old"]=int(a>b)
        out[name+"_new"]=int(d>c)
        out[name+"_both"]=int(a>b and d>c)
    return out

def readout(x,r):
    assert x["id"]==r["id"] and x["qid"]==r["qid"]
    a,b=x["swap"]["nums"]
    assert a in r["good"] and b in r["bad"]
    raw=[r["values"][tag]["judge"][z] for tag in ("orig","swap") for z in (a,b)]
    m=metrics(raw)
    assert m["strict"]==r["swap"]["judge_strict_both"]
    return dict(id=x["id"],qid=x["qid"],arm=r["arm"],good=a,bad=b,observed=raw,**m)

def summary(z):
    assert len({r["id"] for r in z})==len(z)==85
    y=[r["same_id_shift"] for r in z]
    ids=[r["qid"] for r in z]
    counts={k:sum(r[k] for r in z) for k,t in z[0].items() if isinstance(t,int)}
    return dict(n=len(z),questions=len(set(ids)),counts=counts,shift=mean(y),interval=bootstrap(y,ids))

def main():
    hidden()
    tag,*stages=sys.argv[1:]
    assert stages and all(re.fullmatch("[a-z0-9_]+",n) for n in [tag,*stages])
    d=ROOT/tag
    d.mkdir()
    items=panel()
    table={}
    for s in stages:add_arm(table,s,items)
    outputs={}
    for name,b in table.items():
        r=[readout(x,y) for x,y in zip(items,b["data"],strict=True) if x["swap"]]
        outputs[name]=r
        lines(d/(name+".jsonl"),r)
    stats={k:summary(v) for k,v in outputs.items()}
    pairs={}
    for a,b in PAIRS:
        if a not in stats or b not in stats:continue
        assert [r["id"] for r in outputs[a]]==[r["id"] for r in outputs[b]]
        ids=[r["qid"] for r in outputs[a]]
        ds={}
        for k in ("same_id_shift","same_id_correct","strict","odds_both","yes_both","minus_no_both"):
            arr=[x[k]-y[k] for x,y in zip(outputs[a],outputs[b],strict=True)]
            ds[k]=dict(delta=mean(arr),ci=bootstrap(arr,ids),gains=sum(t>0 for t in arr),losses=sum(t<0 for t in arr))
        pairs[a+"-"+b]=ds
    dump(d/"summary.json",dict(groups=stats,pairs=pairs))
    dump(d/"verified.json",dict(api=0,gpu=0,stages={s:sha(ROOT/s/"verified.json") for s in stages},
         plan=sha(PLAN),code=sha(Path(__file__)),files={f.name:sha(f) for f in d.iterdir()}))
    for n,u in stats.items():print(n,u)

if __name__=="__main__":
    main()
