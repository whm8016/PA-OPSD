"""Post-hoc reading of four error words and all first-vs-later annotated spans.

Use frozen old drafts only. The selected words are examples, not a new test set.
"""
import math
import sys
from collections import Counter

from ..tutor_harness20.design import tokenizer
from . import R, dump, lines, read, rows, sha
from .feedback import F, checked
from .window import locate

# One-based indices in the fixed list and in each sampled sequence.
WORDS = {5: (103,"了一个"), 109: (149," +"), 112: (138,"米"), 123: (57,"对")}
ARMS = ("clean","generic","feedback")


def count_changes(people):
    # Average by person first. Negative on the original risk span is desired.
    cases = [x for x in people if x["bad"] is not None]
    sub = {}
    for name, raw in [("all", cases), ("both_types", [a for a in cases if len(a["markers"])==2])]:
        assert all(x["bad"]!=0 and x["good"]!=0 for x in raw)
        sub[name]=dict(n=len(raw), both=sum(x["bad"]<0 and x["good"]>0 for x in raw),
                       risk_only=sum(x["bad"]<0 and x["good"]<0 for x in raw),
                       question_only=sum(x["bad"]>0 and x["good"]>0 for x in raw),
                       neither=sum(x["bad"]>0 and x["good"]<0 for x in raw))
    return sub


def trace(tag, name, source):
    inputs = checked()
    d,score,probe = R/tag,R/name,R/source
    d.mkdir()
    assert read(score/"verified.json")["probe"]==sha(probe/"verified.json")
    assert read(probe/"verified.json")["sha"]==sha(probe/"result/measurements.jsonl")
    assert read(score/"verified.json")["data"]==sha(score/"paired.jsonl")
    old=rows(F/"probe.jsonl")
    src=rows(F/"train.jsonl")
    measured=rows(probe/"result/measurements.jsonl")
    summary=rows(score/"paired.jsonl")
    by={s:[x for x in summary if x["control"]==s] for s in ARMS[:2]}
    details=[]
    marks=Counter()
    tok=tokenizer()
    for raw,p,v,x in zip(old,src,measured,by["generic"],strict=True):
        i=x["i"]
        assert v["i"]==i==raw["i"] and x["id"]==v["id"]==raw["id"]==p["id"]
        hit=locate(p,raw["sample"],tok)
        if not hit:
            assert not x["markers"]
            marks["whole"]+=1
            continue
        assert hit["how"]=="literal" and hit["candidates"]==len(x["markers"])
        assert hit["text"]==x["markers"][0]["quote"]
        typ="math" if hit["kind"]=="数学" else "history"
        marks[typ]+=1
        if len(x["markers"])>1:
            assert x["markers"][1]["kind"]=="数学" and typ=="history"
            assert x["markers"][1]["start"]>=hit["end"]
            marks["history_before_math"]+=1
        if i not in WORDS:
            continue
        pos,s=WORDS[i]
        m=next(k for k in x["markers"] if k["kind"]=="数学")
        assert m["start"]<=pos-1<m["end"]
        words=raw["sample"]
        assert tok.decode([words[pos-1]])==s
        prob={}
        for c in ARMS:
            q=v["conditions"][c]["sample"]
            j=pos-1
            lp=q["lp"][j]
            assert math.isclose(lp,q["token_logit"][j]-q["log_z"][j],abs_tol=1e-4)
            prob[c]=math.exp(lp)
        details.append(dict(i=i,position=pos,word=s,before=tok.decode(words[max(0,pos-18):pos-1]),
                            span=m["quote"],first=hit["text"],probabilities=prob,
                            span_delta=m["delta"],question_delta=x["good"]))
    assert len(old)==128 and len(details)==4
    assert marks["history"]+marks["math"]==inputs["annotated"]
    assert marks["math"]+marks["history_before_math"]==inputs["kinds"]["数学"]
    lines(d/"examples.jsonl",details)
    doc=dict(exploratory=True,fit=0,old=128,api=0,steps=0,first=dict(marks),
             paired={k:count_changes(a) for k,a in by.items()},examples=sha(d/"examples.jsonl"),
             source=sha(score/"verified.json"),script=sha(__file__))
    dump(d/"verified.json",doc)
    print(doc)


if __name__=="__main__":
    trace(*sys.argv[1:])
