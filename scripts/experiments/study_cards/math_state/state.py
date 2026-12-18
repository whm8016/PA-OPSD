"""Single-learner feature function. Sees a public prefix; never a reference or target correctness."""
from dataclasses import dataclass, replace
from datetime import datetime
from math import log1p
import itertools
from ...diagnoser_evidence.evidence import fields
from .common import stem, packet
from .structure import extract, Structure

BUCKETS=("same_goal","change_goal","change_direction")
@dataclass(frozen=True,slots=True)
class Event:
    pos:int
    q:str
    date:datetime
    tags:frozenset
    ok:int|None
    math:Structure
    body:str
    raw:str

def event(raw,pos,hidden=False):
    f=fields(raw)
    body=stem(raw)
    assert f["date"] and f["qid"]
    ok=None if hidden else {"正确":1,"错误":0}[f["result"]]
    return Event(pos,f["qid"],f["date"],frozenset(f["concepts"]),ok,extract(body),body,raw if not hidden else raw.split("\n结果:")[0])

def valid(now,past):
    return [v for v in past if v.pos<now.pos and v.date<now.date and v.q!=now.q and v.ok in (0,1)]

def gap(a,b):
    return (a.date-b.date).total_seconds()/86400

def statistics(now,old):
    """Exactly the ten offline.history_statistics columns on the filtered prefix."""
    relevant=[v for v in old if now.tags & v.tags]
    correct=[x for x in relevant if x.ok]
    n=len(relevant)
    streak=len(list(itertools.takewhile(lambda x:x.ok,reversed(relevant))))
    return [len(old),len(now.tags),n,n,len(correct),len(correct)/n if n else None,
            gap(now,relevant[-1]) if n else None,gap(now,correct[-1]) if correct else None,streak,0]

def relation(a,b):
    result={}
    for f in a.families():
        if f not in b.families():continue
        if a.signature(f)!=b.signature(f): key="change_direction"
        elif a.target==b.target and a.target!="other" and a.given==b.given:key="same_goal"
        else:key="change_goal"
        result[f]=key
    return result

def buckets(now,old):
    """Keep one latest event per item. Same event can support two distinct families."""
    groups={k:[] for k in BUCKETS}
    detail=[]
    latest={v.q:v.pos for v in old}
    if now.math.families():
        for v in old:
            if v.pos!=latest[v.q]:continue
            why=relation(now.math,v.math)
            for k in set(why.values()):groups[k].append(v)
            if why:detail.append(dict(pos=v.pos,q=v.q,ok=v.ok,days=gap(now,v),when=v.date.isoformat(),relation=why))
    return groups,detail

def vector(groups,now,old):
    runs=[]
    for key in BUCKETS:
        bucket=groups[key]
        runs.append(dict(y=[int(v.ok) for v in bucket],lag=[gap(now,v) for v in bucket],
                         dates=len({v.date.date() for v in bucket}),sessions=len({v.date for v in bucket}),
                         between=sum(1 for v in old if bucket and v.date>bucket[-1].date)))
    return runs

def encode(runs):
    counts=[]
    smooth=[]
    for b in runs:
        y=b["y"]
        n=len(y)
        r=sum(y)
        assert n==len(b["lag"]) and all(x>0 for x in b["lag"])
        counts.extend((r,n-r))
        latest=[next((d for flag,d in zip(reversed(y),reversed(b["lag"])) if flag==f),None) for f in [1,0]]
        smooth.extend(((r+1)/(n+2),2/(n+2),int(n==0),b["dates"],b["sessions"],log1p(b["between"]),
                       *(-1 if x is None else log1p(x) for x in latest)))
    return counts,smooth

def recent(now,old):
    state=[]
    for group in (old,old[-5:],old[-20:],old[-50:],[v for v in old if v.date.date()==now.date.date()]):
        n=len(group)
        state.extend(((1+sum(v.ok for v in group))/(n+2),log1p(n)))
    return state

def build(now,old,check=False):
    assert now.ok is None
    assert all(v.date<now.date and v.q!=now.q and v.pos<now.pos for v in old)
    stats=statistics(now,old)
    if check:
        baseline=list(packet.tb.offline.history_statistics([v.raw for v in old],now.raw).values())
        assert baseline==stats,(baseline,stats)
    pools,detail=buckets(now,old)
    runs=vector(pools,now,old)
    counts,smooth=encode(runs)
    return dict(hist=[-1 if x is None else x for x in stats],structure=now.math.features(),counts=counts,smooth=smooth,
                recent=recent(now,old),runs=runs,detail=detail)

def swap(runs,donor):
    """Only replace correctness in an equally supported relation bucket, preserving all observation times."""
    return [dict(b,y=d["y"] if len(b["y"])==len(d["y"]) else b["y"]) for b,d in zip(runs,donor,strict=True)]

def select_donor(available,runs,student):
    # Maximise matched support, then most recent strictly prior query. No correctness used in selection.
    matches=[]
    for other in available:
        if other["student"]==student:continue
        count=sum(len(a["y"]) for a,b in zip(runs,other["runs"],strict=True) if len(a["y"])==len(b["y"]))
        if count:matches.append((count,other["date"],-other["student"],other))
    return max(matches,key=lambda z:z[:-1])[-1] if matches else None
