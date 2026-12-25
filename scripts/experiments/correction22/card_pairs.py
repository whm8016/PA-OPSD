"""Mask the complete 128-learner card inventory before looking up the allowed success list."""
from pathlib import Path
import random
import re
import sys
from . import P,R,sha,qid,card,read,rows,lines,dump,hidden
from . import opportunity as op
from .panel import get_plan

PROTOCOL=R/"成功旧题核对约定.md"
SEED=4222128

def setup(folder):
    folder.mkdir()
    versions=op.version()
    plan=get_plan()
    assert not plan["sealed"]
    ref=rows(op.BASE/"choices.jsonl")
    fit=rows(P/"fit.jsonl")
    assert [r["id"] for r in fit]==plan["fit"] and len(fit)==128
    assert sha(P/"fit.jsonl")=="ac77f64176672b7b0a3d46a0bd4b9c6a80815cd0e00d2a7d968a6b6c3db91052"
    pairs={}
    users=[]
    for i,(row,train,check) in enumerate(zip(fit,op.rec.inputs(),ref,strict=True),1):
        c=train["cur"]
        assert row["id"]==train["sample_id"] and c["q"]==qid(row)
        r,v,d=op.one(i,c,train["h"],card(row)["可引用历史"])
        assert r==check
        assert r["card_after"]==len(v)+{45:1,116:-1}.get(i,0)
        assert c["t"]==r["current"] and all(z["time"]<c["t"] for z in v)
        assert all(z["old"]!=c["q"] for z in v)
        # A card event can be visible even when the ranker dropped it by stem cluster.
        assert [z["old"] for z in v if not z["eligible"]]==(["2422"] if i==116 else [])
        assert len({z["old"] for z in v})==len(v)==r["card"]
        for old in v:
            k=r["q"]+"|"+old["old"]
            assert pairs.setdefault(k,d[k])==d[k]
        users.append(dict(i=i,q=c["q"],image="image_" in op.header(row),current=c["t"],entries=v))
    assert sum(len(u["entries"]) for u in users)==309
    assert sum(u["image"] for u in users)==46
    keys=sorted(pairs)
    random.Random(SEED).shuffle(keys)
    lines(folder/"masked.jsonl",[dict(n=i,now=pairs[k][0],old=pairs[k][1]) for i,k in enumerate(keys,1)])
    lines(folder/"choices.jsonl",users)
    dump(folder/"keys.json",keys)
    dump(folder/"setup.json",dict(**versions,source=sha(P/"fit.jsonl"),code=sha(Path(__file__)),
        extra=sha(PROTOCOL),seed=SEED,n=128,terms=len(keys),dev_readback=False,api=0,steps=0,
        files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    (folder/"notes").mkdir()
    print(len(keys),"pairs, 309 visible events. All 8 choices agree with the archived ranker.")

def check(folder):
    t=op.check(folder)
    assert t["source"]==sha(P/"fit.jsonl") and t["code"]==sha(Path(__file__)) and t["extra"]==sha(PROTOCOL)
    assert t["n"]==128 and t["steps"]==t["api"]==0
    return t

if __name__=="__main__":
    action,name,*rest=sys.argv[1:]
    assert re.fullmatch(r"allcards\d+",name)
    dest=R/name
    if action=="prepare":
        hidden()
        setup(dest)
    else:
        check(dest)
        if action=="mark":
            op.annotate(dest,int(rest[0]),sys.stdin.read())
        elif action=="lock":
            op.lock(dest)
        else:raise ValueError(action)
