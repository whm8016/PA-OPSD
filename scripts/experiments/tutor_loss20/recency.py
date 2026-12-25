"""Independent matrix replay. Does a temporal effect require matching topics?"""
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import re
import sys
import numpy as np
from . import hidden, lines, dump, read, rows, sha, SRC
from ..tutor_state20 import R, K
from ..tutor_state20.features import load
from ..tutor_state20.score import paired

PLAN=R/"近期对照约定.md"
ARCHIVE=R/"occurrence01"
METHODS=("all1","all7","all30","personal","tag","branch","recent","branch_recent")
NEW=METHODS[:3]


def individual(events,expected):
    times=np.array([t.when for t in events],dtype="datetime64[us]").astype(np.int64)
    correct=np.array([t.answer for t in events])
    questions=np.array([t.item.q for t in events])
    assert len(events)>0
    first=[]
    for u in sorted(set(times)):
        now=np.nonzero(times==u)[0]
        before=times<u
        if before.sum()<20:continue
        for q in dict.fromkeys(questions[now]):
            sel=(times==u)&(questions==q)
            if (before&(questions==q)).any() or len(set(correct[sel]))!=1:continue
            first.append(int(np.nonzero(sel)[0][0]))
    assert len(first)==len(expected) and len(first)>0
    for i,z in zip(first,expected,strict=True):
        assert z["when"]==events[i].when.isoformat() and z["q"]==questions[i] and z["y"]==correct[i]
    days=(times[first,None]-times[None,:])/86400000000
    visible=days>0
    assert np.array_equal(visible.sum(1),np.array([z["n"] for z in expected]))
    p=(1+visible.astype(float)@correct)/(2+visible.sum(1))
    assert np.allclose(p,[z["baseline"] for z in expected],atol=1e-13,rtol=0)
    scores={}
    masks={}
    for attr in ("tags","branches"):
        m=sorted(set().union(*(getattr(t.item,attr) for t in events)))
        index={k:j for j,k in enumerate(m)}
        values=np.zeros((len(events),len(index)),np.int16)
        for j,t in enumerate(events):
            for key in getattr(t.item,attr):values[j,index[key]]=1
        masks[attr]=(values[first]@values.T>0)&visible
    weights={"all"+str(t):np.exp2(-days.clip(min=0)/t)*visible for t in (1,7,30)}
    for key,field in (("tag","tags"),("branch","branches"),("recent","tags"),("branch_recent","branches")):
        weights[key]=masks[field].astype(float)
        if key.endswith("recent"):
            weights[key]*=weights["all7"]
    ks=np.array(K)[:,None]
    y=correct[first]
    last=times[first]==max(times[first])
    for key,w in weights.items():
        assert not np.any(w[~visible])
        amount=w.sum(1)
        right=w@correct
        if key not in NEW:
            old=np.array([z["stats"][key] for z in expected])
            assert np.allclose(old[:,:2].T,np.stack((right,amount)),atol=1e-10,rtol=0), (key,float(np.max(
                np.abs(old[:,:2].T-np.stack((right,amount))))))
        pp=(right[None,:]+ks*p)/(amount[None,:]+ks)
        pp[:,amount==0]=p[amount==0]
        loss=(pp-y)**2
        scores[key]=dict(mean=loss.mean(1).tolist(),last=loss[:,last].mean(1).tolist())
    base=(p-y)**2
    scores["personal"]=dict(mean=[float(base.mean())]*len(K),last=[float(base[last].mean())]*len(K))
    return scores


def original(split):
    new,old=[R/(split+version) for version in ("02","01")]
    ok=read(new/"verified.json")
    assert ok["split"]==split and all(sha(new/f)==h for f,h in ok["files"].items())
    before=read(old/"verified.json")
    assert all(sha(ARCHIVE/f)==sig for f,sig in before["code"].items())
    assert all(sha(old/f)==h for f,h in before["files"].items())
    for f in ("people.jsonl","history.jsonl"):
        assert before["files"][f]==ok["files"][f]
    assert all(sha(Path(__file__).parents[1]/"tutor_state20"/f)==h for f,h in ok["code"].items())
    targets=defaultdict(list)
    for x in rows(new/"history.jsonl"):
        targets[x["i"]].append(x)
    out=[]
    for ref,(person,events) in zip(rows(new/"people.jsonl"),load(split),strict=True):
        assert ref["i"]==person["i"] and ref["id"]==person["id"]
        a=individual(events,targets[ref["i"]])
        for key in METHODS[3:]:
            for k,f in (("mean","score"),("last","last_score")):
                assert np.allclose(a[key][k],ref["metrics"][key][f],atol=1e-11,rtol=0)
        out.append(dict(i=ref["i"],n=len(targets[ref["i"]]),metrics=a))
    assert len(out)==len(targets)
    return out


def main():
    hidden()
    cmd,tag,*src=sys.argv[1:]
    assert cmd in ("fit","dev") and len(src)==int(cmd=="dev")
    assert all(re.fullmatch("[a-z0-9_]+",k) for k in (tag,*src))
    p=R/tag
    p.mkdir()
    meta=dict(stage=cmd,plan=sha(PLAN),code=sha(SRC/"recency.py"),source=sha(R/(cmd+"02")/"verified.json"),
              first=sha(R/(cmd+"01")/"verified.json"),api=0,steps=0)
    if cmd=="dev":
        ref=R/src[0]
        flag=read(ref/"verified.json")
        assert flag["stage"]=="fit" and flag["code"]==meta["code"] and flag["plan"]==meta["plan"]
        assert all(sha(ref/f)==h for f,h in flag["files"].items())
        choice=read(ref/"choice.json")
        meta["choice"]=sha(ref/"verified.json")
    data=original(cmd)
    lines(p/"people.jsonl",data)
    if cmd=="fit":
        choice={m:K[int(np.argmin(np.mean([x["metrics"][m]["mean"] for x in data],axis=0)))] for m in METHODS}
        assert all(choice[k]==read(R/"fit02/selected.json")[k] for k in METHODS[3:])
        dump(p/"choice.json",choice)
    s={}
    for name in ("mean","last"):
        scores={m:np.array([x["metrics"][m][name][K.index(choice[m])] for x in data]) for m in METHODS}
        s[name]=dict(n=len(data),mean={m:float(v.mean()) for m,v in scores.items()},
                contrast={a+"-"+b:paired(scores[a]-scores[b]) for a,b in [
                    ("recent","all7"),("branch_recent","all7"),("branch_recent","recent"),("all1","all7"),
                    ("all30","all7"),("all7","personal"),("recent","tag"),("branch","tag")]})
    dump(p/"summary.json",s)
    dump(p/"verified.json",dict(**meta,n=len(data),events=sum(x["n"] for x in data),
            files={v.name:sha(v) for v in p.iterdir()}))
    print(cmd,choice,s["mean"]["mean"],s["mean"]["contrast"]["recent-all7"])


if __name__=="__main__":
    main()
