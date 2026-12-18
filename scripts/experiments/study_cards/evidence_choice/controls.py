"""Within-student model-adjusted comparison, time strata and leave-one-question checks."""
import sys
from pathlib import Path
from collections import Counter
import json

import numpy as np
from .compare import vector, stat, read, load, write, sha

def fit(rows,with_model):
    def column(k):
        return np.array([[float(r[k]==v) for v in sorted({x[k] for x in rows})] for r in rows])
    # Student effects absorb all current-question effects. Project the hit indicator off the controls.
    controls=column("i")
    if with_model:
        controls=np.c_[controls,column("arm")]
    hit=np.array([int(r["match"]) for r in rows],float)
    y=np.array([vector(r["score"]) for r in rows])
    resid=hit-controls@np.linalg.lstsq(controls,hit,rcond=None)[0]
    if np.linalg.norm(resid)<1e-6:return None
    coef=resid@y/(resid@resid)
    return dict(n=len(rows),rank=int(np.linalg.matrix_rank(controls)),df=len(rows)-int(np.linalg.matrix_rank(controls))-1,
                history=float(coef[0]),other=float(coef[1:4].mean()),mean=float(coef[4]))

def run(src,out):
    out.mkdir()
    p=src/"compare01"
    cases=read(p/"all.jsonl")
    selected={r["i"] for r in cases}
    cells=[r for r in read(p/"candidates.jsonl") if r["i"] in selected]
    assert all(r["score"] for r in cells)
    groups=sorted({r["qid"] for r in cells})
    report=dict(people=len(selected),groups=len(groups),controls={},strata={},scores={})
    for k in (False,True):
        report["controls"][str(k)]={"main":fit(cells,k),"leave_out":{q:fit([r for r in cells if r["qid"]!=q],k) for q in groups}}
    dev=read(src/"timeline02/dev.jsonl")
    paired=read(p/"paired.jsonl")
    for t,r in zip(dev,paired,strict=True):
        assert t["id"]==r["id"] and sorted(t["prior"])==r["ref"]
        tag=("visible" if "on_right" in t["expanded"] else "strict_other" if r["ref"] else
             "same_only" if t["same"] and len(t["same"])==len(t["labels"]) else "ambiguous" if t["labels"] else "none")
        r["stratum"]=tag
        r["source"].update({k:k for k in r["scores"]})
    for key in sorted(set(r["stratum"] for r in paired)):
        part=[r for r in paired if r["stratum"]==key]
        tables=report["strata"][key]={}
        for model in ("uniform","repair","paired","sft420","joint314","sft314"):
            tables[model]=stat(part,{model:1})
        for model,control in (("repair","uniform"),("paired","repair"),("uniform","sft420"),("joint314","sft314")):
            tables[model+"-"+control]=stat(part,{model:1,control:-1})
        print(key,len(part),[[round(v[4],3) for v in tables[k]["bounds"]] for k in ("uniform","repair-uniform","uniform-sft420","joint314-sft314")])
    def persons(z):return [r for r in paired if r["qid"]==z]
    common=[q for q in sorted(set(r["qid"] for r in paired)) if {"visible","same_only"}<={t["stratum"] for t in persons(q)}]
    for q in common:
        r=persons(q)
        gg={}
        for tag in ("same_only","visible"):
            part=[v for v in r if v["stratum"]==tag]
            gg[tag]=dict(n=len(part),bounds=stat(part,{"uniform":1})["bounds"])
        report["scores"][q]=gg
    print("model-adjusted",report["controls"]["True"]["main"])
    report["sha"]={str(f):sha(f) for f in (Path(__file__),p/"all.jsonl",p/"paired.jsonl",p/"candidates.jsonl",src/"timeline02/dev.jsonl")}
    (out/"summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),"utf8")


if __name__=="__main__":
    assert __debug__
    run(*map(Path,sys.argv[1:]))
