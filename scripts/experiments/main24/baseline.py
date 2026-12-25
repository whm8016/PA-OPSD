"""Verify the old three comparisons against original responses and official Content slots.
No network transport and no score approximation."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from ..grounded42 import compare as ref
from ..grounded42 import readout
from ..opd_evolution_research import content_deck as deck
from . import DEV,G,J,OLD,R,START,dump,lines,read,rows,sha,verify_plan
from .verify import check_predictions

PAST={"M0":"start","M1":"rawce","M2":"b"}
RESP=G/"pair05/answers.jsonl"
META=G/"pair05/stats.json"
DEST=R/"baselines01"
METRICS=("history_score","strategy_score","coherence_score","comprehension_score")


def record(mark,detail):
    flags=ref.flags(mark)
    flags.update(
        assertion=int(bool(set(mark)&set("HOKB"))),
        cites=int(bool(detail["n"])),outside=int(bool(detail["outside"])),
        missing=int(bool(detail["never"])),ties=int(bool(detail["tied"])),
        empty=int(detail["empty"]),cap=int(detail["cap"]))
    return flags


def counts(data):
    assert len({v["id"] for v in data})==len(data)
    text=[v for v in data if not v["image"]]
    metrics=data[0]["local"]
    out={k:sum(v["local"][k] for v in (text if k in ref.LOCAL_TEXT else data)) for k in metrics}
    assert sum(out[k] for k in "PMUW")==len(text)
    return dict(n=len(data),questions=len(set(x["q"] for x in data)),text=len(text),counts=out)


def interval(now,then):
    assert all(x["id"]==y["id"] and x["image"]==y["image"] and x["q"]==y["q"]
               for x,y in zip(now,then,strict=True))
    pairs={}
    for k in now[0]["local"]:
        rows_=[(x,y) for x,y in zip(now,then,strict=True) if k not in ref.LOCAL_TEXT or not x["image"]]
        if not rows_:
            continue
        a=np.asarray([x["local"][k] for x,y in rows_],dtype=float)
        b=np.asarray([y["local"][k] for x,y in rows_],dtype=float)
        z=ref.contrast(a,b,[x["q"] for x,y in rows_])
        pairs[k]=dict(z,added=int(sum(a>b)),removed=int(sum(a<b)),delta=int(a.sum()-b.sum()))
    return pairs


def historical(name):
    path=R/name
    path.mkdir()
    plan=verify_plan()
    health=read(META)
    assert health["answers"]==sha(RESP)
    assert health["provider"]["commit"]==plan["upstream"] and health["provider"]["model"]==deck.MODEL
    assert health["provider"]["sha"]==deck.GRADER and health["provider"]["url"]==deck.GATEWAY
    assert read(G/"rawce_fit01/verified.json")["start"]==START==read(OLD/"verified.json")["start"]
    f=rows(DEV)
    panel=rows(RESP)
    scored,proofs=ref.load_scores(list(PAST.values()),f)
    vals={}
    data={}
    for new,old in PAST.items():
        answer=readout.key(old)
        assert sha(answer)==health["stats"][old]["sha"]
        responses=rows(answer)
        diag=check_predictions(responses,rows(J/"baseline.jsonl"))
        p=Path(health["annotations"][old]["p"])
        assert sha(p)==health["annotations"][old]["sha"]
        assert sha(p.parent/"lock.json")==health["annotations"][old]["lock"]
        items=[]
        for a,b,c,d in zip(panel,responses,scored[old],rows(p),strict=True):
            assert a["id"]==b["id"]==c["id"]==d["id"]
            r=a[old]
            assert r["mark"]==d and r["content"]==b["content"] and r["scores"]==c["scores"]
            assert len(b["tokens"])==r["tokens"]==r["detail"]["tokens"]
            assert bool(a["image"])==(d["code"][0]=="I")
            score=mean(c["scores"][k] for k in METRICS)
            items.append(dict(i=a["i"],id=a["id"],q=a["q"],image=a["image"],code=d["code"],
                local=record(d["code"],r["detail"]),content=score,overall=c["scores"]["overall_score"],
                key=c["key"],scores=c["scores"],source=old))
        data[new]=items
        lines(path/(new+".jsonl"),items)
        vals[new]=dict(**counts(items),score=mean(x["content"] for x in items),
                       overall=mean(x["overall"] for x in items),sha=sha(path/(new+".jsonl")),
                       actual=sha(answer),proof=proofs[old],label=sha(p),diagnosis=diag)
        assert vals[new]["score"]==health["stats"][old]["mean"]["mean4"]
        assert vals[new]["text"]==86 and vals[new]["n"]==140
    contrast={}
    for a,b in [("M2","M1"),("M2","M0"),("M1","M0")]:
        earlier=health["pairs"].get(PAST[a]+"-"+PAST[b])
        z=ref.contrast(*[np.asarray([e["content"] for e in data[x]]) for x in (a,b)],[e["q"] for e in data[a]])
        if earlier:
            assert earlier["mean4"]==z
        contrast[a+"_"+b]=dict(content=z,local=interval(data[a],data[b]))
    dump(path/"verified.json",dict(meta=sha(META),records=sha(RESP),provider=health["provider"],
         results=vals,pairs=contrast,api=0,fit_now=0,dev_reused=140,seed=42,resamples=20000))
    print("Verified baseline scores and labels", {k:x["score"] for k,x in vals.items()})


def retrieval():
    v=read(DEST/"verified.json")
    assert v["meta"]==sha(META) and v["records"]==sha(RESP) and v["api"]==0
    out={}
    for arm,info in v["results"].items():
        p=DEST/(arm+".jsonl")
        assert sha(p)==info["sha"]
        out[arm]=rows(p)
    return out


if __name__=="__main__":
    historical(sys.argv[1])
