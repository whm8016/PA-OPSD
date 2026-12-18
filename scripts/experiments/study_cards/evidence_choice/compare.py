"""Verified score replays. No model or evaluator calls."""
import json
import sys
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np

from ..harness.cross_scores import stat, vector, KEYS
from ..lesson_rank.evaluate import bind
from .choose import ROOT, BASE, NAMES, PACK, read, load, sha, write, pools, mentioned, fields

BUNDLE=ROOT/"longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
ARC=ROOT/"tutor_claims_20261216_r1/archive01"


def collect(public, protocol):
    catalog=load(ARC/"summary.json")
    assert all(protocol[k]==v for k,v in catalog["protocol"].items())
    data=[]
    seen=set()
    refprompt=None
    assert len(catalog["sources"])==20
    for group,d in catalog["sources"].items():
        f=ROOT/d["source"]
        ev=ROOT/group/"evaluation"
        assert sha(f)==d["response"] and sha(ev/"scores.jsonl")==d["grades"]
        assert sha(ev/"config.json")==d["config"]
        cfg=load(ev/"config.json")
        assert all(cfg[k]==v for k,v in catalog["protocol"].items())
        arm=group.split("/")[-1]
        raw=read(f)
        assert len(raw)==140 and cfg["sha256"][arm]==d["response"]
        scores=[z for z in read(ev/"scores.jsonl") if z["arm"]==arm]
        assert len(scores)==len(set(t["id"] for t in scores))==d["n"]
        mp={z["id"]:z["content_scores"] for z in scores}
        assert set(mp)<=set(t["id"] for t in raw)
        if refprompt is None:
            refprompt=read(ROOT/catalog["sources"]["grounded_opd_bupt_20261215_r1/uniform"]["source"])
        for i,(z,p,b) in enumerate(zip(raw,public,refprompt,strict=True)):
            assert z["id"]==p["id"]==b["id"] and z["prompt"]==b["prompt"] and z["prediction"]==b["prediction"]
            k=z["id"],z["content"]
            seen.add(k)
            data.append(dict(i=i+1,id=z["id"],arm=group,text=z["content"],score=mp.get(z["id"]),cap=len(z["tokens"])>=192))
    assert len(seen)==2766 and len(data)==2800 and sum(bool(t["score"]) for t in data)==2776
    return data


def paired(rows):
    if not rows:
        return None
    labels,inv=np.unique([r["qid"] for r in rows],return_inverse=True)
    m=len(labels)
    x=np.array([r["limits"] for r in rows])
    y=np.zeros((m,2,3))
    np.add.at(y,inv,x)
    weights=np.random.default_rng(42).multinomial(m,[1/m]*m,size=10000)
    sample=(weights@y.reshape(m,-1)/(weights@np.bincount(inv))[:,None]).reshape(-1,2,3)
    return dict(n=len(x),clusters=m,bounds=x.mean(0).tolist(),
                ci=[np.quantile(sample[:,s,:],p,axis=0).tolist() for s,p in enumerate((.025,.975))],
                same_question_weight=(y/np.bincount(inv)[:,None,None]).mean(0).tolist())


def contrast(rows,kind):
    sets=defaultdict(lambda:[[],[]])
    for r in rows:
        if kind=="no_cap" and r["cap"]:continue
        if kind=="complete" and not r["score"]:continue
        sets[r["i"]][int(r["match"])].append(r)
    result=[]
    for i,(no,yes) in sorted(sets.items()):
        if not (yes and no):continue
        def avg(items,fill):
            a=np.array([vector(r["score"]) if r["score"] else [fill]*6 for r in items]).mean(0)
            return np.array([a[0],a[1:4].mean(),a[4]])
        lim=[(avg(yes,v)-avg(no,6-v)).tolist() for v in [1,5]]
        result.append(dict(i=i,qid=yes[0]["qid"],yes=len(yes),no=len(no),limits=lim))
    return result


def run(frozen,out):
    assert __debug__
    out.mkdir()
    lock=load(frozen/"lock.json")
    assert lock["selection"]==sha(frozen/"selection.jsonl") and lock["plan"]==sha(frozen.parent/"预案.md")
    assert lock["code"]==sha(Path(__file__).with_name("choose.py"))
    public=read(PACK/"public.jsonl")
    cache,info=bind(public,load(PACK/"manifest.json"))
    selected=read(frozen/"selection.jsonl")
    gold=read(BUNDLE/"gold.jsonl")
    refs=read(ROOT/"harness_release_20261216_r2/paired.jsonl")[-140:]
    _,dev=pools()[:420],pools()[420:]
    data=[]
    for r,p,g,b,d in zip(selected,public,gold,refs,dev,strict=True):
        assert r["id"]==p["id"]==g["_key"]==b["id"]==d["id"]
        assert r["content"]==p["texts"][NAMES.index(r["choices"]["main"])]
        eligible={v["q"]:v["pos"] for v in d["pool"] if v["unique"]}
        good={v["q"] for v in d["pool"] if v["unique"] and v["x"][4]}
        rr=mentioned(g["content"]) & set(eligible)
        assert sorted(eligible[h] for h in rr)==b["content"]
        vis={v.splitlines()[0][1:-1] for v in fields(p["public"][1]["content"])[1]["可引用历史"]}-{r["qid"]}
        hit={k:bool(set(r["cited"][a])&rr&vis) for k,a in r["choices"].items()}
        data.append(dict(i=r["i"],id=r["id"],qid=r["qid"],ref=sorted(rr),good=sorted(good&set(r["good"])),
            hit=hit,source=r["choices"],scores={k:v.get(r["id"]) for k,v in cache.items()}))
    write(out/"paired.jsonl",data)
    assert len(data)==140 and sum(bool(r["ref"]) for r in data)==69
    summary={"lock":lock,"receipts":info,"keys":KEYS,"strategies":{}}
    for k in selected[0]["choices"]:
        stats=dict(mean=stat(data,{k:1}),hit=sum(t["hit"][k] for t in data),
                   changed=[t["i"] for t in data if t["source"][k]!=BASE])
        if k!="original":
            stats["delta"]=stat(data,{k:1,"original":-1})
        summary["strategies"][k]=stats
        print(k,stats["hit"],[v[4] for v in stats["mean"]["bounds"]],[v[4] for v in stats["delta"]["bounds"]] if k!="original" else "")
    archive=collect(public,info["protocol"])
    candidates={}
    for r in archive:
        b=data[r["i"]-1]
        cited=mentioned(r["text"])-{b["qid"]}
        if len(cited)!=1 or not cited<=set(b["good"]):continue
        key=r["id"],r["text"]
        if key not in candidates or (not candidates[key]["score"] and r["score"]):
            candidates[key]=dict(**r,qid=b["qid"],match=bool(cited&set(b["ref"])),citation=next(iter(cited)))
    rows=list(candidates.values())
    write(out/"candidates.jsonl",rows)
    summary["comparisons"]={}
    summary["candidate_counts"]=dict(rows=len(rows),scored=sum(bool(r["score"]) for r in rows))
    for k in ["all","no_cap","complete"]:
        contrasts=contrast(rows,k)
        write(out/(k+".jsonl"),contrasts)
        v=summary["comparisons"][k]=paired(contrasts)
        print(k,v)
    summary["archive"]=sha(ARC/"summary.json")
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),"utf8")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
