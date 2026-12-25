"""Join signed zero-update readouts by person. No permission to generate or to tune."""
from collections import Counter
from statistics import mean
from pathlib import Path
import sys
import re
import math
from . import ROOT, SRC, ARM, PLAN, sha, dump, read, rows
from .__main__ import arm_meta
from .score import summarize
from .panel import panel
from ..dk_teacher128.compare import bootstrap

PAIRS=(("b0","sft"),("b1","b0"),("b2","b1"),("b3","b1"),("b4","b3"),("b5","b1"),
       ("b5","b0"),("b5","b8"),("b6","b1"),("b7","b2"),
       ("live","b0"),("always","b0"),("live","always"),("select","b0"),("brief","b0"),
       ("select","brief"),("mask","b0"),("placebo","b0"),("mask","placebo"))

MEASURES = {
    "all_select":("actual","pick_gap",140), "mixed_select":("actual","pick_gap",110),
    "all_recent":("actual","recent",140), "all_general":("actual","any",140),
    "mixed_read":("actual","judge_gap",110), "mixed_select_both":("actual","pick_strict",110),
    "mixed_read_both":("actual","judge_strict",110), "swap_select_both":("swap","pick_strict_both",85),
    "swap_read_both":("swap","judge_strict_both",85), "swap_select_avg":("swap","pick_average",85),
    "swap_read_avg":("swap","judge_average",85)
}

def add_arm(dest,stage,items):
    job=ROOT/stage
    sig=read(job/"verified.json")
    assert sig["passed"] and not sig["smoke"] and sig["steps"]==sig["api"]==0
    assert sig["bind"]==sha(job/"payload/bind.json") and sig["summary"]==sha(job/"metrics.json")
    assert sig["records"]==sha(job/"people.jsonl")
    cfg=read(job/"payload/bind.json")
    assert cfg["plan"]==sha(PLAN)
    ret=read(job/"returned.json")
    assert ret["exit"]==0 and all(sha(job/f)==h for f,h in ret["files"].items())
    details=rows(job/"people.jsonl")
    for v in cfg["arms"]:
        k=v["key"]
        assert v==arm_meta(k)
        src=job/"result"/(k+".jsonl")
        measurements=rows(src)
        info,people=summarize(items,measurements,k)
        assert info==read(job/"metrics.json")[k]
        assert people==[y for y in details if y["arm"]==k]
        if k in dest:
            assert dest[k]["data"]==people,("duplicate readout changed",k,stage)
            dest[k]["stages"].append(stage)
        else:
            dest[k]=dict(stages=[stage],data=people,aggregate=info,source=sha(src),model=v["sha"])


def values(group,label):
    category,metric,n=MEASURES[label]
    pts=[]
    for person in group["data"]:
        if n==110 and not person["mixed"]:
            continue
        if category=="swap" and person["swap"] is None:
            continue
        x=person[category][metric]
        assert -1.00001<=x<=1.00001 and math.isfinite(x)
        pts.append((person["id"],person["qid"],x))
    assert len(pts)==n and len({z[0] for z in pts})==n
    return pts


def pack(g):
    p={k:values(g,k) for k in MEASURES}
    measures={k:dict(n=len(x),mean=mean(v for i,q,v in x),qids=len(set(q for i,q,v in x))) for k,x in p.items()}
    return dict(stages=g["stages"],adapter=g["model"],file=g["source"],measures=measures,
                select=measures["mixed_select"]["mean"],read=measures["mixed_read"]["mean"],
                recent=measures["all_recent"]["mean"],pick=sum(v for i,q,v in p["swap_select_both"]),
                judge=sum(v for i,q,v in p["swap_read_both"]),aggregates=g["aggregate"])


def paired(g,h):
    result={}
    for name in MEASURES:
        a,b=values(g,name),values(h,name)
        assert [(i,q) for i,q,v in a]==[(i,q) for i,q,v in b]
        diff=[u[2]-v[2] for u,v in zip(a,b,strict=True)]
        qids=[q for i,q,z in a]
        result[name]=dict(n=len(diff),q=len(set(qids)),effect=mean(diff),ci95=bootstrap(diff,qids),
                          improved=sum(v>0 for v in diff),worse=sum(v<0 for v in diff),tied=sum(v==0 for v in diff))
    return result

def combine(tag,stages):
    assert all(re.fullmatch("[a-z0-9_]+",t) for t in [tag,*stages])
    assert len(stages)==len(set(stages))
    dest=ROOT/tag
    dest.mkdir()
    items=panel()
    data={}
    for stage in stages:
        add_arm(data,stage,items)
    report=dict(groups={k:pack(g) for k,g in data.items()},
                paired={k+"-"+j:paired(data[k],data[j]) for k,j in PAIRS if k in data and j in data})
    dump(dest/"summary.json",report)
    dump(dest/"verified.json",dict(steps=0,api=0,verified=True,summary=sha(dest/"summary.json"),
        inputs={s:sha(ROOT/s/"verified.json") for s in stages},code=sha(SRC/"compare.py"),
        plan=sha(PLAN),complete=set(data)==set(ARM)|{"sft"}))
    print([(k,round(v["select"],3),round(v["read"],3),v["pick"],v["judge"]) for k,v in report["groups"].items()])

if __name__=="__main__":
    combine(sys.argv[1],sys.argv[2:])
