"""Rebuild the five visible student-state fields twice. No current answer, diagnosis label or development prose is used."""
from collections import Counter
from datetime import datetime
from statistics import median
import sys
import numpy as np
from . import R,P,read,rows,dump,lines,sha,qid,header,card,hidden
from .panel import get_plan
from ..tutor_readout20 import PINS, OFFICIAL
from ..dk_teacher128 import MATCH
from ..education21.records import TRAIN,TABLE,EXPECTED
from ..education21.probe import scrub
from ..tutor_evolve20.lesson import template
from ..study_cards.classifier_content import features,kind,unpack
from ..diagnoser_evidence.evidence import fields
from ..study_cards.content_opsd import messages

def group(x):
    q=header(x).split("\n知识点:")[0].split("\n",2)[2].split("\nA:")[0]
    return template(scrub(q))

def as_row(x,current,hist,i):
    assert len(hist)==199 and "当前题\n"+current==header(x)
    now=fields(current)["date"]
    all_times=[fields(h)["date"] for h in hist]
    kept=[h for h,t in zip(hist,all_times,strict=True) if t<now]
    assert all(t<=now for t in all_times)
    removed=[]
    for seq in (hist,kept):
        _,b,_=features(current,seq,(np.zeros(0),np.zeros(0)))
        # dk_teacher128.prepare removes same-number historical text after computing the statistics.
        old=b["可引用历史"]
        b["可引用历史"]=[h for h in old if h.splitlines()[0]!="["+qid(x)+"]"]
        removed.append(len(old)-len(b["可引用历史"]))
        assert b==card(x) and messages(current,dict(x,card=b))==x["public"],(i,"card or public differs")
    assert removed[0]==removed[1]
    visible=b["可引用历史"]
    assert all(h in kept and fields(h)["qid"]!=fields(current)["qid"] for h in visible)
    n=len(visible)
    hits=[h for h in visible if fields(h)["result"]=="正确"]
    assert n<=4
    exact=sum(kind(h)==kind(current) for h in hits)
    same,effective=b["同题型相关历史"]
    return dict(i=i,q=qid(x),deployed=x["prediction"],image="image_" in header(x),
        removed=removed[0],earlier_same_question=sum(h.splitlines()[0]=="["+qid(x)+"]" for h in kept),
        kept=len(kept),same_time=len(hist)-len(kept),visible=n,correct=len(hits),wrong=n-len(hits),
        same_kind_correct=exact,seen=b["相关作答数"],won=b["正确数"],delay=b["距最近相关作答天数"],
        same_type=effective,same_won=same,clear=bool(hits and len(hits)==n),mixed=0<len(hits)<n,
        none_right=not hits,all_older=all(h in kept for h in visible))

def run(dest):
    get_plan()
    dest.mkdir()
    assert sha(TRAIN)==EXPECTED[TRAIN] and sha(TABLE)==EXPECTED[TABLE] and sha(OFFICIAL)==PINS[OFFICIAL]
    source={x["sample_id"]:x for x in rows(TRAIN)}
    fit=rows(P/"fit.jsonl")
    dev=rows(P/"dev.jsonl")
    rawdev=rows(OFFICIAL)
    whole=rows(MATCH/"sft420.jsonl")
    assert len(whole)==len(source)==420 and set(source)=={z["id"] for z in whole}
    assert len(fit)==128 and len(dev)==140
    assert all(z["id"]==x["_key"] for z,x in zip(dev,rawdev,strict=True))
    index={r["question_id"]:r["cluster"] for r in rows(TABLE)}
    assert all(qid(z) in index for z in whole+dev)
    records={}
    for k,xs in [("fit",fit),("dev",dev)]:
        bound=[unpack(source[z["id"]]) for z in xs] if k=="fit" else [(u["question_info"],u["history_info"]) for u in rawdev]
        rr=[as_row(x,*source_pair,i) for i,(x,source_pair) in enumerate(zip(xs,bound,strict=True))]
        lines(dest/(k+".jsonl"),rr)
        records[k]=dict(n=len(rr),visible=sum(a["visible"] for a in rr),tied_people=sum(a["same_time"]>0 for a in rr),
           same_time=sum(a["same_time"] for a in rr),history=199*len(rr),related=sum(a["seen"] for a in rr),
           flags={q:sum(a[q] for a in rr) for q in ("clear","mixed","none_right","image","all_older")},
           correct_visible=sum(a["correct"] for a in rr),wrong_visible=sum(a["wrong"] for a in rr),
           no_same_kind_success=sum(a["same_kind_correct"]==0 for a in rr),median_related=median(a["seen"] for a in rr),
           removed=[z["i"] for z in rr if z["removed"]],earlier_same_question=sum(z["earlier_same_question"] for z in rr),
           position_counts=dict(Counter(z["visible"] for z in rr)),public_repeated=len(rr),hash=sha(dest/(k+".jsonl")))
    assert [records[k]["visible"] for k in ["fit","dev"]]==get_plan()["card_counts"]
    overlap={}
    for k,panel in (("fit",fit),("whole",whole)):
        flags={}
        for t,fn in dict(student=lambda y:y["id"].split("||")[0],item=qid,template=group,cluster=lambda y:index[qid(y)]).items():
            values=set(map(fn,panel))
            ix=[i for i,x in enumerate(dev) if fn(x) in values]
            if t in ("student","item"):assert not ix
            flags[t]=dict(count=len(ix),questions=len({qid(dev[j]) for j in ix}),dev=ix)
        overlap[k]=flags
    dump(dest/"verified.json",dict(panel=records,overlap=overlap,api=0,steps=0,source=sha(TRAIN),
                   table=sha(TABLE),gold_text_used=False,blind=False))
    print(records,{k:{t:p["count"] for t,p in z.items()} for k,z in overlap.items()})
if __name__=="__main__":
    hidden()
    run(R/sys.argv[1])
