"""Audit changes vs absolute ranks on two immutable replays of the old draft."""
from pathlib import Path
import math
import re
import statistics
import sys
from . import R, BASE, read, rows, dump, lines, sha, hidden
from .panel import get_plan

COLS = ("public","teacher","generic","feedback")


def compare(before, after):
    assert len(before)==len(after)>0 and all(math.isfinite(v) for v in before+after)
    pairs=list(zip(before,after,strict=True))
    change=[b-a for a,b in pairs]
    return dict(n=len(before),before=sum(a>0 for a in before),after=sum(b>0 for b in after),
        to_new=sum(a<=0<b for a,b in pairs),lost=sum(b<=0<a for a,b in pairs),
        up=sum(d>0 for d in change),down=sum(d<0 for d in change),equal=change.count(0),
        shift=statistics.fmean(change),best=max(after),worst=min(after),
        mean_before=statistics.fmean(before),mean_after=statistics.fmean(after))


def segment(entry, new, old):
    assert new and old and new[0]!=old[0]
    for name, seq in (("a",new),("b",old)):
        assert len(seq)==len(entry[name]) and all(math.isfinite(v) and v<=0 for v in entry[name])
    return statistics.fmean(entry["a"])-statistics.fmean(entry["b"])


def inspect(label, files):
    from safetensors import safe_open
    import torch
    torch.set_num_threads(1)
    d=R/label
    v=read(d/"verified.json")
    assert v["arm"]=="probe" and v["api"]==v["steps"]==0 and v["forward"]==128 and v["parent"]==BASE
    assert sha(d/"pairs.jsonl")==v["pairs"] and v["forward_logits"]==168
    for path in ("result/probabilities.jsonl","result/decisions.safetensors"):
        assert sha(d/path)==read(d/"returned.json")["files"][path]
    assert sha(d/"payload/bind.json")==v["bind"]
    assert sha(d/"payload/probe.jsonl")==read(d/"payload/bind.json")["sha"]["probe.jsonl"]
    for name in ("result/probabilities.jsonl","result/decisions.safetensors","payload/probe.jsonl",
                 "payload/bind.json","verified.json","pairs.jsonl","returned.json"):
        files[str(d/name)]=sha(d/name)
    xs=rows(d/"payload/probe.jsonl")
    ys=rows(d/"result/probabilities.jsonl")
    assert [x["id"] for x in xs]==[y["id"] for y in ys]==get_plan()["fit"] and len(xs)==128
    ref={r["i"]:r for r in rows(d/"pairs.jsonl") if r["test"]=="action"}
    assert len(ref)==36
    result=[]
    with safe_open(d/"result/decisions.safetensors",framework="pt",device="cpu") as f:
        for i,(x,y) in enumerate(zip(xs,ys,strict=True)):
            assert i==x["i"]==y["i"]
            p=dict(i=i,q=x["question"])
            result.append(p)
            if i not in ref:
                assert not y["positions"] and not x["eligible"]
                continue
            a,=[z for z in x["eligible"] if z["name"]=="action"]
            b,=[z for z in y["positions"] if z["name"]=="action"]
            n,o=a["a"],a["b"]
            k=b["k"]
            assert k==ref[i]["k"]==a["k"] and x["old"][k:k+len(o)]==o
            assert n[0]==ref[i]["new"]==b["a"] and o[0]==ref[i]["old"]==b["b"]
            p.update(k=k,l_new=len(n),l_old=len(o),first={},step={})
            for name in COLS:
                h=b["conditions"][name]
                assert h["index"]==len(y["prompts"][name])+k-1
                raw=f.get_tensor(f"{i}_action_{name}")
                assert raw.numel()==152064
                first=float(raw[n[0]])-float(raw[o[0]])
                step=segment(h,n,o)
                assert abs(first-ref[i][name])<1e-4 and abs(step-ref[i][name+"_step"])<1e-9
                p["first"][name]=first
                p["step"][name]=step
    return result

def run(tag):
    assert re.fullmatch(r"preference\d+",tag)
    out=R/tag
    out.mkdir()
    files={str(Path(__file__)):sha(Path(__file__))}
    status={}
    inputs=set()
    detail={}
    for item in ("probe_fit01","probe_fit51"):
        items=inspect(item,files)
        inputs.add(sha(R/item/"payload/probe.jsonl"))
        selected=[v for v in items if "first" in v]
        assert len(items)==128 and len(selected)==36
        obs={}
        for col in ("first","step"):
            def find(name):
                return [z[col][name] for z in selected]
            obs[col]={k:compare(find(k),find("feedback")) for k in ("public","teacher","generic")}
        status[item]=obs
        lines(out/(item+".jsonl"),items)
        detail[item]=sha(out/(item+".jsonl"))
    assert len(inputs)==1
    sizes={k:statistics.median(z[k] for z in selected) for k in ("l_new","l_old")}
    sizes["longer"]=sum(z["l_new"]>z["l_old"] for z in selected)
    result=dict(stats=status,lengths=sizes,files=files,details=detail,panel=128,eligible=36,scope="old_drafts",
        fit=0,forward=0,dev=0,steps=0,api=0)
    dump(out/"verified.json",result)
    print(tag,sizes,status)


if __name__=="__main__":
    hidden()
    run(*sys.argv[1:])
