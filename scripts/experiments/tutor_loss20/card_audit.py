"""Reconstruct the public LongTutor aggregates, including strict clock and slot order."""
from collections import Counter
import json
import re
import sys
from pathlib import Path
from statistics import median
import numpy as np

from . import R, SRC, FIT, DEV, rows, lines, sha, dump, hidden
from ..dk_teacher128 import card
from ..tutor_retrieval20 import RAW, PINS
from ..tutor_retrieval20.ranking import load_projected, parse_history, fields
from ..study_cards import classifier_content as cc
from ..study_cards import trajectory


def reconstruct(current,history):
    # Public book-keeping is independent of the IRT snapshot used by the upstream classifier.
    blank=(np.array([]),np.array([]))
    _,brief,_=cc.features(current,history,blank)
    q=fields(current)
    same=brief["可引用历史"]
    brief["可引用历史"]=[r for r in same if fields(r)["qid"]!=q["qid"]]
    return brief,len(same)-len(brief["可引用历史"])


def single(uid,raw,c,public):
    current,history=parse_history(raw)
    original=[f"[{q}]\n{body}\n时间: {t}\n结果: {r}" for q,body,t,r in history]
    q=fields(current)
    past=[fields(r) for r in original]
    assert len(past)==199 and all(t["date"]<=q["date"] for t in past)
    strict=[r for t,r in zip(past,original,strict=True) if t["date"]<q["date"]]
    related=[(t,r) for t,r in zip(past,original,strict=True) if t["date"]<q["date"] and
        t["result"] in {"正确","错误"} and set(t["concepts"])&set(q["concepts"])]
    brief,removed=reconstruct(current,original)
    earlier,removed2=reconstruct(current,strict)
    assert earlier==brief==public==json.loads(c.split("\n学情记录\n",1)[1]) and removed==removed2
    assert len(related)==public["相关作答数"]
    visible=public["可引用历史"]
    assert all(text in strict and fields(text)["qid"]!=q["qid"] for text in visible)
    assert all(r in [s for _,s in related] for r in visible)
    assert len(visible)<=4
    bits=["对" if fields(s)["result"]=="正确" else "错" for s in visible]
    assert bits==sorted(bits)
    other=[r for t,r in related if t["qid"]!=q["qid"]]
    wout,_=reconstruct(current,[r for r in strict if fields(r)["qid"]!=q["qid"]])
    # Rebuilding the slot table after removing an old attempt can fill a slot vacated by filtering.
    delta=[k for k in public if k!="可引用历史" and public[k]!=wout[k]]
    slots=trajectory.make_card(current,original)["evidence"]
    pick={}
    for name,rec in slots.items():
        s=original[rec["pos"]-1]
        if s in visible:
            pick[name]=dict(slot=visible.index(s)+1,question=rec["qid"],days=rec["days"])
        else:
            assert fields(s)["qid"]==q["qid"]
    return dict(id=uid,qid=q["qid"],n=len(original),strict=len(strict),tied=199-len(strict),
                related=len(related),related_right=public["正确数"],same_kind=public["同题型相关历史"],
                gap=public["距最近相关作答天数"],prior_same_related=len(related)-len(other),
                display_removed=removed,aggregates_changed_if_excluding_same_question=delta,
                visible=len(visible),hidden_other=len(other)-len(visible),
                full_reselection_changes_display=wout["可引用历史"]!=visible,
                order="".join(bits),slot_roles=pick)


def pack(data):
    return dict(n=len(data),clock_unchanged=len(data),exact_cards=len(data),
        records=sum(x["n"] for x in data),strict=sum(x["strict"] for x in data),
        ties=sum(x["tied"] for x in data),people_tied=sum(x["tied"]>0 for x in data),
        related=sum(x["related"] for x in data),median=median(x["related"] for x in data),
        minimum=min(x["related"] for x in data),maximum=max(x["related"] for x in data),
        visible=sum(x["visible"] for x in data),empty=sum(x["visible"]==0 for x in data),
        hidden=sum(x["hidden_other"]>0 for x in data),order=dict(Counter(x["order"] for x in data)),
        numbers=dict(Counter(x["visible"] for x in data)),
        people_old_same=sum(bool(x["prior_same_related"]) for x in data),
        people_old_same_removed=sum(bool(x["display_removed"]) for x in data),
        people_changed=sum(bool(x["aggregates_changed_if_excluding_same_question"]) for x in data),
        reselected=sum(x["full_reselection_changes_display"] for x in data))


def main():
    hidden()
    tag=sys.argv[1]
    assert re.fullmatch("[a-z0-9_]+",tag)
    p=R/tag
    p.mkdir()
    summary={}
    for split,source in (("fit",FIT),("dev",DEV)):
        assert sha(RAW[split])==PINS[RAW[split]]
        public=rows(source)
        group=[]
        for x,(uid,raw,c) in zip(public,load_projected(split),strict=True):
            assert uid==x["id"] and c==x["public"][1]["content"].split("\n预测诊断")[0]
            group.append(single(uid,raw,c,card(x)))
        lines(p/(split+".jsonl"),group)
        summary[split]=pack(group)
        print(split,summary[split],flush=True)
    dump(p/"summary.json",summary)
    dump(p/"verified.json",dict(roles=sha(Path(trajectory.__file__)),features=sha(Path(cc.__file__)),
        api=0,steps=0,entry=sha(SRC/"card_audit.py"),fit=sha(FIT),dev=sha(DEV),raw={k:sha(v) for k,v in RAW.items()},
        files={f.name:sha(f) for f in p.iterdir()}))


if __name__=="__main__":main()
