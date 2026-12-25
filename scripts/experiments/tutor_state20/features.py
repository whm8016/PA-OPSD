"""Everything in a target feature is available strictly before the target timestamp."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby
import json
from math import fsum
from . import METHODS, STATIC, RAW, PINS, rows, read, sha, REBUILD
from ..tutor_retrieval20.ranking import load_projected, parse_history, fields
from ..study_cards.classifier_content import kind


@dataclass(frozen=True)
class Question:
    q: str
    tags: frozenset
    form: tuple
    paths: frozenset
    branches: frozenset
    structure: tuple | None


@dataclass(frozen=True)
class Entry:
    item: Question
    when: datetime
    answer: int


def static():
    assert sha(STATIC)==PINS[STATIC]
    catalog={}
    for x in rows(STATIC):
        paths=frozenset(tuple(v.split(" > ")) for v in x["paths"])
        branches=frozenset(k[:3] for k in paths if len(k)>=3)
        m=x["math"]
        key=(m["op"],m["goal_key"]) if m and not x["has_image"] and m["op"] and m["goal_key"] else None
        catalog[x["question_id"]]=(paths,branches,key)
    assert len(catalog)==7652
    return catalog


def item(text,catalog):
    f=fields(text)
    return Question(f["qid"],frozenset(f["concepts"]),kind(text),*catalog[f["qid"]])


def weight(a,b,days):
    assert days>0
    shared=not a.tags.isdisjoint(b.tags)
    branch=not a.branches.isdisjoint(b.branches)
    leaf=not a.paths.isdisjoint(b.paths)
    same=a.form==b.form
    comparable=a.structure is not None and b.structure==a.structure
    decay=2**(-days/7)
    return (shared,branch,leaf,shared and same,decay if shared else 0,comparable,
            decay if branch else 0,branch and same)


def summarize(target,when,events):
    assert all(z.when<when and z.item.q!=target.q for z in events)
    bag=[[] for _ in METHODS[1:]]
    for t in events:
        age=(when-t.when).total_seconds()/86400
        for bucket,w in zip(bag,weight(target,t.item,age),strict=True):
            if w>0:
                bucket.append((w,t.answer))
    counts=[]
    for b in bag:
        counts.append((fsum(w*y for w,y in b),fsum(w for w,y in b),len(b)))
    return dict(baseline=(1+sum(z.answer for z in events))/(len(events)+2),
                stats=dict(zip(METHODS[1:],counts,strict=True)))


def replay(events):
    seen=set()
    old=[]
    report=Counter()
    seq=[]
    for stamp,group in groupby(sorted(events,key=lambda z:z.when),key=lambda z:z.when):
        cur=list(group)
        questions=defaultdict(list)
        for event in cur:
            questions[event.item.q].append(event)
        for q,targets in questions.items():
            report["raw"]+=len(targets)
            report["duplicates"]+=len(targets)-1
            if len({x.answer for x in targets})!=1:
                report["conflict"]+=1
                continue
            if len(old)<20:
                report["cold"]+=1
                continue
            if q in seen:
                report["repeated"]+=1
                continue
            x=targets[0]
            f=summarize(x.item,stamp,old)
            seq.append(dict(when=stamp.isoformat(),q=q,y=x.answer,n=len(old),**f))
            report["targets"]+=1
        old.extend(cur)
        seen.update(questions)
    assert sum(report[x] for x in ("duplicates","conflict","cold","repeated","targets"))==len(events)
    return seq,dict(report)


def take_visible(remaining,text):
    if remaining[text]<=0:
        return False
    remaining[text]-=1
    return True


def load(split):
    assert sha(RAW[split])==PINS[RAW[split]]
    expected=REBUILD/(split+".jsonl")
    assert sha(expected)==read(REBUILD/"verified.json")["files"][expected.name]
    cat=static()
    for i,((uid,raw,c),orig) in enumerate(zip(load_projected(split),rows(expected),strict=True),1):
        assert uid==orig["id"]
        current,history=parse_history(raw)
        target=item(current,cat)
        assert target.q==orig["qid"]
        end=fields(current)["date"]
        card=json.loads(c.split("\n学情记录\n")[1])
        vis=Counter(card["可引用历史"])
        events=[]
        trace=[]
        tied=same=0
        for q,b,t,y in history:
            stamp=datetime.fromisoformat(t)
            assert y in ("错误","正确") and stamp<=end
            if stamp==end:
                tied+=1
                continue
            if q==target.q:
                same+=1
                continue
            text=f"[{q}]\n{b}\n时间: {t}\n结果: {y}"
            old=item(text,cat)
            z=Entry(old,stamp,int(y=="正确"))
            events.append(z)
            days=(end-stamp).total_seconds()/86400
            w=weight(target,old,days)
            trace.append(dict(q=q,stamp=t,days=days,y=z.answer,visible=take_visible(vis,text),
                tag=w[0],branch=w[1],leaf=w[2],structure=w[5],form=w[3],
                shared=sorted(target.tags & old.tags),prefix=max((k for a in target.paths for b in old.paths
                    for k in range(1,min(len(a),len(b))+1) if a[:k]==b[:k]),default=0)))
        assert len(trace)+same+tied==199 and tied==orig["tied"]
        assert sum(u["tag"] for u in trace)+orig["prior_same_related"]==orig["related"]
        assert sum(u["visible"] for u in trace)==orig["visible"] and not any(vis.values())
        yield dict(i=i,id=uid,current=target.q,tied=tied,excluded_same=same,trace=trace),events
