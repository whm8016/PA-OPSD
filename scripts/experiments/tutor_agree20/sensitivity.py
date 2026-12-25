"""Local-only, post-lock check using frozen second readings in the sampled rows."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import traceback

from ..tutor_loss20.history_review import JOBS, verified
from . import SAMPLE, dump, freeze, lines, log, qid, read, rows, sha, signed, stage
from .agreement import complete
from .panel import load
from .review import bind_hash, validate_code

CONTRASTS=(("b1","b0"),("r1","r0"),("b6","b1"),("select","b0"),("brief","b0"))
PRIMARY="158ff5eaa0ff3d65b920f9b888d6aeeee5111903d1ecd1ab6c2813eb6c2f320a"
RECHECK="96e02b72ab05218e717d3a0810ee69ffba3bf4218128aaf1ecdbbef4b363c78c"

def aggregate(arm,ref):
    assert arm.keys()==ref.keys() and len(arm)==86
    out={}
    for col in ("first","mixed"):
        out[col]={}
        for k in "EPU"+"D":
            d=[int(arm[i][col]==k)-int(ref[i][col]==k) for i in arm]
            out[col][k]=dict(delta=sum(d),plus=d.count(1),minus=d.count(-1),same=d.count(0))
        assert sum(v["delta"] for v in out[col].values())==0
    out["sign"]={}
    for k in "EPUD":
        a,b=(out[c][k]["delta"] for c in ("first","mixed"))
        out["sign"][k]=("flipped" if a*b<0 else "lost" if a and not b else "gained" if b and not a else "same")
    return out

def run(dest):
    second,mapping=complete("lock06")
    assert sha(stage("lock06")/"locked.json")==PRIMARY
    recheck=stage("recheck01")
    assert sha(recheck/"complete.json")==RECHECK
    assert signed(recheck,"complete.json")["study"]=="primary"
    orig={}
    proof=rows(recheck/"occurrences.jsonl")
    expanded={(r["group"],r["ix"]):r for r in proof}
    assert len(expanded)==len(mapping)==432
    for f in read(recheck/"first_files.json"):
        p=Path(f["path"])
        assert sha(p)==f["sha"] and p.parent.name!="dkpluslabels01"
        for r in rows(p):
            assert r["key"] not in orig
            orig[r["key"]]=r
    dev,_,selected=load()
    sample={r["ix"] for r in selected}
    text=read(SAMPLE/"panel.json")["text_indices"]
    assert sample<=set(text) and len(sample)==24 and len(text)==86
    groups=sorted({x for c in CONTRASTS for x in c})
    panel={}; sources={}; totals={}; changes={}
    for group in groups:
        data,receipt=verified(JOBS[group])
        assert len(data)==len(dev)==140
        assert all(x["id"]==y["id"] for x,y in zip(data,dev,strict=True))
        sources[group]=receipt
        panel[group]={}
        for i in text:
            answer=data[i]["content"]
            q=qid(dev[i])
            key=bind_hash(q,answer)
            original=orig[key]
            assert original["q"]==q
            validate_code(original["main"]+original["disclosure"],original["excerpt"],original["reason"],answer)
            first=original["main"]
            mixed=first
            if i in sample:
                r=expanded[group,i]
                assert r["key"]==key and r["first"][0]==first
                mixed=second[key]["main"]
                assert mixed==r["second"][0]
            panel[group][i]=dict(group=group,ix=i,q=q,key=key,second_used=i in sample,first=first,mixed=mixed)
        totals[group]={c:{k:sum(x[c]==k for x in panel[group].values()) for k in "EPUD"} for c in ("first","mixed")}
        changes[group]=[x for x in panel[group].values() if x["first"]!=x["mixed"]]
        assert all(x["ix"] in sample for x in changes[group])
    contrasts={a+"-"+b:aggregate(panel[a],panel[b]) for a,b in CONTRASTS}
    dump(dest/"summary.json",dict(denominator=86,replace=24,remaining=62,group_counts=totals,
                                  changes=changes,paired=contrasts,inputs=sources))
    lines(dest/"decisions.jsonl",[v for people in panel.values() for v in people.values()])
    shutil.copyfile(Path(__file__),dest/"sensitivity.py")
    h=freeze(dest,"complete.json",["sensitivity.py","decisions.jsonl","summary.json"],
             scope="post-hoc panel sensitivity only",main_lock=PRIMARY,first_receipt=RECHECK,
             sample=sha(SAMPLE/"frozen.json"),groups=groups,api=0,gpu=0,official_scores=0)
    print(h,totals)
    for c,t in contrasts.items(): print(c,[(k,t["first"][k]["delta"],t["mixed"][k]["delta"],t["sign"][k]) for k in "EPUD"])

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("stage")
    dest=stage(p.parse_args().stage)
    dest.mkdir(exist_ok=False)
    log(dest,"start")
    try:
        run(dest)
        log(dest,"done")
    except BaseException as err:
        log(dest,"failed",reason=type(err).__name__,trace=traceback.format_tb(err.__traceback__))
        raise
