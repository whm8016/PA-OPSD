"""Audit the fallback *targets* independently from the online reviewer and model outputs."""
from collections import Counter
import sys
from . import R,P,DK,read,rows,dump,lines,sha,hidden
from .readback import records,recover,RUBRIC
from .grade import fit_jobs
from .data import make_fit
from ..expert21 import encode

def deck(dir):
    dir.mkdir(); (dir/"batches").mkdir()
    fit=make_fit()
    items=[dict(id=x["id"],text=x["content"],ntokens=len(encode(x["content"]))+1) for x in fit]
    blind,key=records(fit,dict(demo=items))
    assert len(items)==128
    for name,ls in [("demo",items),("blind",blind),("key",key)]:lines(dir/(name+".jsonl"),ls)
    dump(dir/"verified.json",dict(mode="control",n=128,distinct=128,arms=["demo"],seed=42022,api=0,
           files={p.name:sha(p) for p in dir.glob("*.jsonl")},answers=sha(DK/"demo.jsonl"),rubric=sha(RUBRIC)))

def summary(dest,tag,labels):
    d=R/tag
    marks=recover(d)["demo"]
    dest.mkdir()
    assert sha(DK/"demo.jsonl")==read(d/"verified.json")["answers"]
    original=rows(P/"fit.jsonl")
    rows_by={}
    for z,x in zip(marks,original,strict=True):
        z["prior"]=z["reply"]==x["content"]
    assert sum(z["prior"] for z in marks)==13
    def stats(data):
        return dict(n=len(data),text=sum(not z["image"] for z in data),math_text=sum(not z["image"] and z["error"] for z in data),
                 **{k:sum(z[k] for z in data) for k in ("prior","error","progress","direct","unsupported","flip","process","elsewhere","transfer")})
    totals=dict(all=stats(marks),old=stats([z for z in marks if z["prior"]]),new=stats([z for z in marks if not z["prior"]]))
    if labels:
        for key,job in fit_jobs(labels).items():
            detail=rows(job/"detail.jsonl")
            assert [z["id"] for z in marks]==[z["id"] for z in detail]
            used=[z for z,t in zip(marks,detail) if not t["accepted"] and t["ce"]]
            assert all(z["ntokens"]==t["ce"] for z,t in zip(marks,detail) if not t["accepted"] and t["ce"])
            totals[key]=stats(used)
            rows_by[key]=[x["i"] for x in used]
    lines(dest/"targets.jsonl",marks)
    dump(dest/"verified.json",dict(counts=totals,used=rows_by,source=tag,audit=sha(d/"lock.json"),
         raw=sha(dest/"targets.jsonl"),labels=labels,api=0))
    print(totals)
if __name__=="__main__":
    hidden()
    mode,tag,*args=sys.argv[1:]
    if mode=="pack":deck(R/tag)
    elif mode=="summary":summary(R/tag,args[0],args[1:])
    else:raise ValueError(mode)
