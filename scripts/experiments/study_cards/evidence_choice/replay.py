"""Replay dispatch with strictly earlier history, then bind receipts."""
from pathlib import Path
import json
import sys

import joblib
import numpy as np

from .dispatch import inputs, RAW, ALIGN, label, classify, parse, unpack, load, read, write, sha
from .compare import stat, PACK, bind, vector


def run(src,d,out):
    assert __debug__
    out.mkdir()
    locked=load(d/"lock.json")
    assert all(sha(Path(p))==v for p,v in locked["hashes"].items())
    model=joblib.load(d/"main.joblib")
    data=read(d/"dispatch.jsonl")
    prom=read(RAW.parent/"dev_prompts.jsonl")
    cards=read(ALIGN/"panel01/inputs/dev.jsonl")
    x=np.load(d/"dev.npy")
    n=0
    for i,(r,t,z) in enumerate(zip(data,prom,cards,strict=True)):
        cur,h=unpack(t)
        earlier=[v for v in h if parse(v)["date"]<parse(cur)["date"]]
        n+=int(len(h)!=len(earlier))
        new="### INTERACTION HISTORY\n"+"\n\n".join(earlier)+"\n\n### CURRENT QUESTION\n"+cur
        item=dict(sample_id=t["sample_id"],messages=[t["messages"][0],dict(role="user",content=new)])
        assert np.array_equal(x[i],inputs(item,z["public"]))
    assert np.array_equal(model.predict_proba(x)[:,1],np.array([r["p"]["main"] for r in data]))
    print("same features after removal",n)
    pub=read(PACK/"public.jsonl")
    cache,info=bind(pub,load(PACK/"manifest.json"))
    dev=read(src/"timeline02/dev.jsonl")
    rows=[]
    for i,(r,b,p) in enumerate(zip(data,dev,pub,strict=True)):
        assert r["id"]==p["id"]==b["id"] and r["qid"]==b["qid"]
        scores={a:cache[a].get(r["id"]) for a in ("uniform","repair")}
        rows.append(dict(i=i+1,id=r["id"],qid=r["qid"],target=label(b),scores=scores,
                    source=dict(**r["choices"],uniform="uniform",repair="repair")))
    write(out/"paired.jsonl",rows)
    report=dict(replay=n,lock=sha(d/"lock.json"),receipts=info,conditions={},entry=sha(Path(__file__)))
    for name in rows[0]["source"]:
        result=report["conditions"][name]=dict(summary=stat(rows,{name:1}))
        if name=="uniform":continue
        result["delta"]=stat(rows,{name:1,"uniform":-1})
        if name!="repair":
            result["dev"]=classify([r["target"] for r in rows],[t["p"][name] for t in data])
        changed=[r for r in rows if r["source"][name]=="repair"]
        result["changes"]=len(changed)
        observed=[vector(r["scores"]["repair"])-vector(r["scores"]["uniform"]) for r in changed if all(r["scores"].values())]
        result["valid_change"]=len(observed)
        result["wtl"]=[sum(int(np.sign(z[4])==k) for z in observed) for k in (1,0,-1)]
        print(name,result.get("dev"),result["wtl"],[z[4] for z in result["delta"]["bounds"]],[z[4] for z in result["delta"]["ci"]])
    (out/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),"utf8")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
