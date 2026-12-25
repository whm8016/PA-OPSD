"""Audit visibility of the reference independently from its content score."""
import math
import re
import sys
from pathlib import Path
from statistics import mean
from collections import Counter

from . import R, DEV, DK, SRC, rows, dump, lines, sha, read, hidden
from ..dk_teacher128 import qid
from ..dk_teacher128.compare import pair
from ..tutor_readout20 import GOLD, OFFICIAL, PINS
from ..tutor_readout20.history import scope, inspect, REF
from ..opd_evolution_research import content_deck as deck


def references():
    assert all(sha(p)==PINS[p] for p in (GOLD,DEV,OFFICIAL))
    sc,gs=deck.source()
    joined=[]
    for i,(x,y,u) in enumerate(zip(rows(DEV),gs,rows(OFFICIAL),strict=True)):
        assert x["id"]==y["_key"]==u["_key"]
        ev=scope(x,u)
        gold=sc._norm_text(y["content"])
        evidence=inspect(x,ev,dict(content=gold,tokens=[]))
        facts=evidence["refs"]
        unseen={k:v for k,v in facts.items() if not v["card"]}
        old=[k for k,v in unseen.items() if v["prior"]]
        same=[k for k,v in unseen.items() if not v["prior"] and v["same"]]
        unknown=[k for k,v in unseen.items() if not v["prior"] and not v["same"]]
        inside=[k for k,v in facts.items() if v["card"]]
        group=("none" if not facts else "in_card" if not unseen else
               "older" if len(old)==len(unseen) else "tied" if len(same)==len(unseen) else "other")
        assert len(inside)+len(old)+len(same)+len(unknown)==len(facts)
        joined.append(dict(i=i+1,id=x["id"],qid=qid(x),group=group,content=gold,refs=facts,inside=inside,
                           older=old,same_only=same,unknown=unknown,visible=sorted(evidence["card_facts"])))
    assert len(joined)==140
    return joined


def audit(dest):
    z=references()
    raw=rows(DK/"joint01/result/responses.jsonl")
    sc,gs=deck.source()
    archived=rows(DK/"content/joint.jsonl")
    checks=[]
    for r,g,p,item in zip(z,gs,raw,archived,strict=True):
        assert r["id"]==p["id"]==item["id"]==g["_key"]
        # bind intercepts before transmission and asserts that the complete user prompt
        # contains exactly the gold and model strings. No public student history.
        key=deck.bind(sc,sc._norm_text(p["content"]),r["content"])
        assert key==item["key"]
        checks.append(key)
    top=Counter(item["group"] for item in z)
    assert top=={"none":30,"in_card":48,"older":21,"tied":41}
    result=dict(n=len(z),questions=len(set(r["qid"] for r in z)),groups=dict(top),any_inside=sum(bool(r["inside"]) for r in z),
           all_earlier=sum(bool(r["refs"]) and not r["same_only"] for r in z),
           any_earlier=sum(bool(r["older"] or r["inside"]) for r in z),
           ids={k:sum(len(r[k]) for r in z) for k in ("inside","older","same_only","unknown")},
           outside=sum(bool(r["older"] or r["same_only"]) for r in z),verified_prompts=len(checks))
    assert result["any_earlier"]==72 and result["any_inside"]==58
    lines(dest/"items.jsonl",z)
    dump(dest/"summary.json",result)
    dump(dest/"verified.json",dict(api=0,steps=0,code=sha(Path(__file__)),commit=deck.UPSTREAM,grader=deck.GRADER,
             upstream_gold=sha(GOLD),official=sha(OFFICIAL),dev=sha(DEV),summary=sha(dest/"summary.json"),
             items=sha(dest/"items.jsonl"),archived=sha(DK/"content/joint.jsonl")))
    print(result)


def compare(dest,audit_tag,report_tag,history_tag):
    import numpy as np
    p=R/audit_tag
    assert read(p/"verified.json")["items"]==sha(p/"items.jsonl")
    z=rows(p/"items.jsonl")
    rep=R/report_tag
    assert sha(rep/"responses.jsonl")==read(rep/"verified.json")["sha"]["responses.jsonl"]
    answers=rows(rep/"responses.jsonl")
    hs=R/history_tag
    info=read(hs/"verified.json")
    cmps=read(rep/"summary.json")["analysis"]["all"]["pairs"]
    arms=list(answers[0]["responses"])
    columns={}
    matrix={}
    for k in arms:
        assert info["files"][k+".jsonl"]==sha(hs/(k+".jsonl"))
        g=rows(hs/(k+".jsonl"))
        group=[]
        for ref,x,o in zip(z,answers,g,strict=True):
            t=x["responses"][k]
            assert x["id"]==o["id"]==ref["id"] and t["text"]==o["text"]
            hist=t["scores"]["history_score"] if t["scores"] else None
            flags=o["flags"]
            group.append(dict(i=ref["i"],id=o["id"],qid=ref["qid"],group=ref["group"],history=hist,mean4=t["mean4"],
                    copied=sorted(set(ref["refs"]) & set(o["refs"])),
                    copied_outside=sorted((set(ref["older"]) | set(ref["same_only"])) & set(o["refs"])),
                    outside=flags["outside"],never=flags["never"],same=flags["same_only"],
                    stale=flags["stale"],risk=flags.get("risk"),exact_false=flags.get("claim_wrong"),
                    text=t["text"],source=t["record"]["source"] if t["record"] else None))
        lines(dest/(k+".jsonl"),group)
        columns[k]=group
        matrix[k]={m:np.array([r[m] if r[m] is not None else np.nan for r in group])
                   for m in ("history","mean4")}
    results={}
    for name in ("all","none","in_card","older","tied"):
        ix=[i for i,r in enumerate(z) if name=="all" or r["group"]==name]
        ids=[z[i]["qid"] for i in ix]
        out={}
        for k in arms:
            s=[columns[k][i] for i in ix]
            valid=[r for r in s if r["history"] is not None]
            out[k]=dict(n=len(s),valid=len(valid),history=mean(r["history"] for r in valid) if valid else None,
                mean4=mean(r["mean4"] for r in valid) if valid else None,
                counts={v:sum(bool(r[v]) for r in s) for v in ("copied","copied_outside","stale","outside","never","risk","exact_false")},
                high={v:sum(bool(r[v]) and r["history"]>=4 for r in valid) for v in ("stale","outside","never","risk","exact_false")})
        tests={}
        for cmp in cmps:
            a,b=cmp.split("-")
            tests[cmp]={k:pair(matrix[a][k][ix],matrix[b][k][ix],ids) for k in ("history","mean4")}
        results[name]=dict(out=out,tests=tests)
    dump(dest/"summary.json",results)
    dump(dest/"verified.json",dict(api=0,n=140,arms=arms,code=sha(Path(__file__)),files={f.name:sha(f) for f in dest.iterdir()}))
    print(results["all"]["out"])


def main():
    hidden()
    cmd,tag,*args=sys.argv[1:]
    assert all(re.fullmatch("[a-z0-9_]+",v) for v in [tag,*args])
    dest=R/tag
    dest.mkdir()
    if cmd=="audit":audit(dest)
    elif cmd=="compare":compare(dest,*args)
    else:raise ValueError(cmd)

if __name__=="__main__":main()
