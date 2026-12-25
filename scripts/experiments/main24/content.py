"""Compute official request fingerprints locally and account for cache gaps.

No endpoint call or credential acquisition. Only complete identical-score groups can
be given a mean. Unavailable scores and conflicting old cached judgments stay blank.
"""
from collections import defaultdict,Counter
from statistics import mean
from pathlib import Path
import sys

from ..opd_evolution_research import content_deck as deck
from ..grounded42.compare import load_scores
from . import R,G,DEV,J,read,rows,dump,lines,sha,verify_plan
from .baseline import METRICS,DEST,META,RESP,retrieval
from .readout import public


def load_archive(dev):
    info=read(DEST/"verified.json")
    assert read(META)["provider"]==info["provider"]
    assert info["provider"]["sha"]==deck.GRADER and info["provider"]["model"]==deck.MODEL
    assert info["provider"]["url"]==deck.GATEWAY
    pool=retrieval()
    more,proof=load_scores(["a","clean","cleance"],dev)
    pool.update(more)
    cache=defaultdict(list)
    for k,items in pool.items():
        for x,z in zip(items,dev,strict=True):
            assert x["id"]==z["id"]
            if x["scores"]:
                cache[x["id"],x["key"]].append(dict(arm=k,scores=x["scores"]))
    return cache,dict(previous=sha(DEST/"verified.json"),others=proof,provider=info["provider"])


def interpret(records):
    if not records:
        return "missing",None
    if not all(v["scores"]==records[0]["scores"] for v in records):
        return "conflicting",None
    return "identical",records[0]["scores"]


def schedule(tag,*names):
    d=R/tag
    d.mkdir()
    plan=verify_plan()
    dev=rows(DEV)
    originals=rows(J/"baseline.jsonl")
    sc,official=deck.source()
    assert plan["upstream"]==deck.UPSTREAM
    cache,proof=load_archive(dev)
    ref={x["_key"]:sc._norm_text(x["content"]) for x in official}
    paths=public(names) if names else {"historical":J/"b02/result/responses.jsonl"}
    unique=set()
    reuse={}
    for key,p in paths.items():
        slots=[]
        for x,y,b in zip(dev,rows(p),originals,strict=True):
            assert x["id"]==y["id"]==b["id"] and x["prediction"]==y["prediction"]==b["prediction"]
            assert y["prompt"]==b["prompt"]
            prompt=deck.bind(sc,sc._norm_text(y["content"]),ref[x["id"]])
            candidates=cache.get((x["id"],prompt),[])
            status,scores=interpret(candidates)
            if scores is None:
                unique.add((x["id"],prompt))
            slots.append(dict(id=x["id"],key=prompt,status=status,scores=scores,
                              source=[z["arm"] for z in candidates]))
        assert len(slots)==140
        lines(d/(key+".jsonl"),slots)
        seen=Counter(z["status"] for z in slots)
        valid=seen["identical"]
        out=dict(total=140,reused=valid,categories=dict(seen),path=str(p),answer=sha(p),
                 binding=sha(d/(key+".jsonl")),score=None)
        if valid==140:
            out["score"]=mean(mean(t["scores"][k] for k in METRICS) for t in slots)
        reuse[key]=out
    if not names:
        assert reuse["historical"]["reused"]==140
        assert reuse["historical"]["score"]==read(DEST/"verified.json")["results"]["M2"]["score"]
    dump(d/"verified.json",dict(api=0,proof=proof,reuse=reuse,
        unmatched_distinct=len(unique),planned_requests=0,reason="no new network scoring"))
    print("offline only",{k:v["categories"] for k,v in reuse.items()},"unique missing",len(unique))


if __name__=="__main__":
    schedule(*sys.argv[1:])
