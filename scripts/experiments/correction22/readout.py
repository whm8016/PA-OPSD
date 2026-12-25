"""Read-only expansion of the paired evidence page. No generation, training or judging."""
import sys,math,statistics
from pathlib import Path
from collections import Counter
from . import R,read,rows,dump,sha,hidden
from .paired import source,detail,render,DEV,NAMES
from .startpoint import CLOSED,CFG,LEGACY
from .opportunity import check

def reason(z):
    src=z["record"]
    if src is None:
        assert z["scores"] is None
        return ""
    path=Path(src["source"])
    assert path.is_relative_to(R) or path==LEGACY/"sft420/evaluation/scores.jsonl"
    assert sha(path)==src["sha"] and src["scores"]==z["scores"]
    if z["reused"]:
        assert src["id"]==z["id"] and src["key"]==z["key"]
        t,=[u for u in rows(path) if u["id"]==z["id"] and u["arm"]=="sft420"]
        assert (t["reason"],t["content_scores"])==(src["reason"],z["scores"])
        return t["reason"]
    v=read(path)
    assert (v["key"],v["slot"],v["scores"])==(z["key"],z["slot"],z["scores"])
    return v["reason"] or ""

def options(cards):
    summary=read(cards/"verified.json")
    home=R/summary["source"]
    assert sha(cards/"inspected.jsonl")==summary["data"]
    assert sha(home/"lock.json")==summary["locked"]
    assert sha(R/"wording01/verified.json")==summary["local"]
    local=read(R/"wording01/verified.json")["inputs"]
    assert local["localdev01"]==sha(R/"localdev01/verified.json")
    check(home)
    keys=read(home/"keys.json")
    stems=rows(home/"masked.jsonl")
    def one(t):
        if t is None:return None
        n=t["n"]
        assert keys[n-1]==t["q"]+"|"+t["old"] and stems[n-1]["n"]==n
        return dict(old=t["old"],body=stems[n-1]["old"],ok=t["ok"],visible=t["visible"],
                    label=t["label"],reason=t["reason"],time=t["time"][:10])
    out=[]
    for row in rows(cards/"inspected.jsonl"):
        acc=row["availability"]
        d={k:one(row["picks"][k]) for k in ("text_full","math_full","math_card")}
        out.append(dict(i=row["i"],q=row["q"],valid=acc["any_direct"],miss=not acc["any_direct"] and
             d["math_full"]["label"]=="2",only_wrong=acc["only_wrong"],entries=[one(j) for j in row["entries"]],**d))
    assert len(out)==140 and sum(d["valid"] for d in out)==89 and sum(d["miss"] for d in out)==10
    return out

def attach(dev,start,op):
    assert all(sha(R/t/"verified.json")==h for t,h in CLOSED.items())
    stamp=read(start/"verified.json")
    assert stamp["source"]==CLOSED and stamp["config"]==CFG and stamp["n"]==140
    assert stamp["scores"]==sha(start/"records.jsonl") and stamp["scheduled"]==sha(start/"schedule.json")
    assert read(start/"schedule.json")["first"]==read(R/"initial01/verified.json")["user_file"]
    src={a:rows(R/"scores01"/(a+".jsonl")) for a in DEV}
    src["sft"]=rows(start/"records.jsonl")
    ids=rows(R/"localdev01/sft.jsonl")
    opts=options(op)
    for i,(person,pick,rec) in enumerate(zip(dev,opts,ids,strict=True)):
        assert (i+1,person["q"])==(pick["i"],pick["q"])
        assert len(person["history"])==len(pick["entries"])
        for h,e in zip(person["history"],pick["entries"],strict=True):
            assert h.splitlines()[0]=="["+e["old"]+"]" and h.endswith("正确" if e["ok"] else "错误")
        person["audit"]=pick
        for a,v in person["replies"].items():
            z=src[a][i]
            assert (z["id"],z["index"])==(rec["id"],i)
            scores=[z["scores"][k] for k in NAMES[1:]] if z["scores"] else None
            if a=="sft":
                assert v["initial"] and v["text"]==rec["reply"] and v["scores"] is None
                v.update(assessed=True,scores=scores,mean=statistics.mean(scores[:4]) if scores else None)
            else:assert scores==v["scores"]
            v.update(reused=z["reused"],judge=reason(z))

def run(tag,devname,expname,score,starttag,op):
    hidden()
    labels=[devname,score,starttag,op]
    assert devname=="localdev01" and score=="scores01" and op=="sourcecheck01"
    assert all(t.isalnum() for t in labels+[tag]) and (expname=="-" or expname.isalnum())
    dest=R/tag;dest.mkdir()
    dev=source(devname,False,score)
    attach(dev,R/starttag,R/op)
    exp=[]
    if expname!="-":
        labels.append(expname)
        exp=source(expname,True)
    meta=detail(dev,exp)
    if not exp:del meta["exp"]
    stats=read(R/"main01/verified.json")["metrics"]["all"]["arms"]
    stats["sft"]=read(R/starttag/"verified.json")["metrics"]["all"]["sft"]
    for a,u in meta["dev"].items():
        assert u["valid"]==stats[a]["valid"] and u["n"]==140
        assert math.isclose(u["mean"],stats[a]["mean"]["mean4"],abs_tol=1e-10)
    html=render(dest,dict(dev=dev,exp=exp),meta)
    dump(dest/"verified.json",dict(inputs={t:sha(R/t/"verified.json") for t in labels},
         manifest=sha(R/"content/schedule.json"),meta=meta,html=html,api=0,
         program={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name("paired.py"),Path(__file__).with_name("paired.html")]}))
    print(tag,html,{a:c["valid"] for a,c in meta["dev"].items()})

if __name__=="__main__":run(*sys.argv[1:])
