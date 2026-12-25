"""How much verifiable, on-branch experience was available in each fixed input?"""
from collections import Counter, defaultdict
from statistics import mean
import re
import sys
from pathlib import Path
from . import R, O, lines, read, rows, sha, dump, hidden
from .history_review import CONTRASTS
from ..dk_teacher128.compare import bootstrap

ORDER=O/"tutor_transfer20_20261220_r1/order01"
TRACE=O/"tutor_state20_20261220_r1/dev02"
PLAN=R/"旧题与当前关系.md"
RULES=("first","latest","available")
STATS=("in_card","first_right","branch","both","leaf","leaf_right","mixed")
FLAGS=("both","branch","first_right","not_recent","both_clear")


def options(x,y):
    assert x["id"]==y["id"] and x["qid"]==y["current"]
    facts=x["facts"]
    support=[z for z in y["trace"] if z["visible"]]
    assert Counter((z["num"],z["stamp"],z["correct"]) for z in facts)==Counter(
           (z["q"],z["stamp"],bool(z["y"])) for z in support)
    eligible={}
    for f in facts:
        code=f["num"]
        choices=[v for v in support if v["q"]==code]
        assert len({(v["branch"],v["leaf"]) for v in choices})==1
        oks={v["y"] for v in choices}
        branch=choices[0]["branch"]
        leaf=choices[0]["leaf"]
        eligible[code]=dict(in_card=True,first_right=oks=={1},branch=branch,both=branch and oks=={1},
                            leaf=leaf,leaf_right=leaf and oks=={1},mixed=len(oks)>1)
    present=any(t["branch"] for t in eligible.values())
    good=next((k for k,v in eligible.items() if v["both"]),None)
    bucket="available" if good else "no_right" if present else "coarse_only" if facts else "empty"
    return eligible,good,bucket


def pick(choices,key):
    return dict(choices.get(key,{k:False for k in STATS}))


def summarize(archive):
    stage=R/archive
    sign=read(stage/"verified.json")
    assert all(sha(stage/k)==v for k,v in sign["files"].items())
    assert sha(ORDER/"dev.jsonl")==read(ORDER/"verified.json")["sha"]["dev.jsonl"]
    assert sha(TRACE/"current.jsonl")==read(TRACE/"verified.json")["files"]["current.jsonl"]
    arms=list(read(stage/"summary.json")["groups"])
    series={k:rows(stage/(k+".jsonl")) for k in arms}
    data=[]
    for i,(x,y) in enumerate(zip(rows(ORDER/"dev.jsonl"),rows(TRACE/"current.jsonl"),strict=True)):
        opts,good,bucket=options(x,y)
        vals={k:pick(opts,x[k]["num"]) for k in ("first","latest")}
        vals["available"]=pick(opts,good)
        for k,q in series.items():
            u=q[i]
            assert u["id"]==x["id"] and u["qid"]==x["qid"]
            flags=u["flags"]
            v=pick(opts,u["first"])
            assert flags["first_right"]==v["first_right"] and flags["first_inside"]==v["in_card"]
            v.update(number=u["first"],none=u["first"] in ("",None),
                     outside=flags["outside"],stale=flags["stale"],risk=flags["risk"],
                     not_recent=bool(v["both"] and flags["stale"]),
                     both_clear=bool(v["both"] and not flags["stale"]))
            vals[k]=v
        data.append(dict(i=i+1,q=x["qid"],id=x["id"],group=bucket,choices=opts,metrics=vals))
    assert len(data)==140
    stat={}
    for group in ("all","available","coarse_only","no_right","empty"):
        sub=[v for v in data if group=="all" or v["group"]==group]
        count={}
        for k in [*RULES,*arms]:
            it=[v["metrics"][k] for v in sub]
            names=STATS if k in RULES else (*STATS,"none","stale","not_recent","both_clear","risk","outside")
            count[k]={z:sum(e[z] for e in it) for z in names}
        stat[group]=dict(n=len(sub),counts=count)
    pairs={}
    for a,b in CONTRASTS:
        if a not in arms or b not in arms:continue
        comp={}
        for name in FLAGS:
            diff=[int(d["metrics"][a][name])-int(d["metrics"][b][name]) for d in data]
            comp[name]=dict(gain=diff.count(1),loss=diff.count(-1),delta=sum(diff),pct=100*mean(diff),
                            ci=[t*100 for t in bootstrap(diff,[v["q"] for v in data])])
        pairs[a+"-"+b]=comp
    return data,dict(arms=arms,groups=stat,pairs=pairs)


def main():
    hidden()
    tag,stage=sys.argv[1:]
    assert all(re.fullmatch(r"[a-z0-9_]+",t) for t in (tag,stage))
    dest=R/tag
    dest.mkdir()
    data,stat=summarize(stage)
    lines(dest/"items.jsonl",data)
    dump(dest/"summary.json",stat)
    dump(dest/"verified.json",dict(api=0,gpu=0,steps=0,stage=stage,plan=sha(PLAN),code=sha(Path(__file__)),
        history=sha(R/stage/"verified.json"),order=sha(ORDER/"verified.json"),trace=sha(TRACE/"verified.json"),
        files={f.name:sha(f) for f in dest.iterdir()}))
    print({k:s["n"] for k,s in stat["groups"].items()},stat["groups"]["all"])


if __name__=="__main__":
    main()
