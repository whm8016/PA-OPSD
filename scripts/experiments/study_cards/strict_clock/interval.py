"""Post-hoc same-clock sensitivity. Tied answers never reach either classifier."""
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from .model import encode, predict, readout, unpack_public
from .train import raw_rows, data, dump, lines, start
from ..harness.experiment import root
from ..harness.features import fields


def views(cur, h):
    c=fields(cur)
    tied=[]
    before=[]
    for s in h:
        metadata=fields(s.split("\n结果:")[0])
        if metadata["date"]>c["date"]:
            raise ValueError("future")
        if metadata["date"]==c["date"]:
            tied.append(bool(set(metadata["concepts"])&set(c["concepts"])))
        else:
            before.append(s)
    return encode(cur,before),bool(tied),any(tied)


def zero_gap(x):
    out=dict(x,hist=x["hist"].copy(),core=x["core"].copy())
    # These are sensitivity settings, not reconstructed student outcomes.
    out["hist"][6:8]=[0,0]
    out["core"][3:5]=[0.,0.]
    out["core"][8]=0.
    return out


def frozen_pred(old, features):
    tok,scale=old["transform"]
    core=np.array([t["core"] for t in features])
    x=hstack([tok.transform([t["text"] for t in features]),scale[0].transform([t["hist"] for t in features]),.3*scale[1].transform(core)],format="csr")
    return readout(old["tree"],core,old["models"]["base0"].predict(x))


def select(normal, sensitivity, allow):
    return sensitivity if allow and normal=="Recall Failure" else normal


def run(out):
    assert __debug__
    d=out.parent/"fit01"
    for k,v in data.read_json(d/"freeze.json").items():
        assert data.digest(d/k)==v
    model=joblib.load(d/"model.joblib")
    oldfile=root/"harness_paired_20261216_r1/model420.joblib"
    assert data.digest(oldfile)==data.read_json(root/"harness_verify_20261216_r1/config.json")["artifacts"][oldfile.name]
    old=joblib.load(oldfile)
    _,stage,dev=raw_rows()
    candidates=[]
    contexts=[]
    for row in stage+dev:
        cur,h=unpack_public(row)
        assert len(h)==199
        x,any_tie,shared=views(cur,h)
        # Strip all tied bodies and results, and reverse only their display.
        same=[s for s in h if fields(s)["date"]==fields(cur)["date"]]
        stripped=[s for s in h if fields(s)["date"]<fields(cur)["date"]]
        changed=stripped+["[0]\n隐去\n知识点:"+s.split("\n知识点:")[1].split("\n结果:")[0]+"\n结果: 隐去" for s in same[::-1]]
        assert views(cur,changed)==(x,any_tie,shared)
        candidates.append(x)
        contexts.append(dict(id=row["sample_id"],qid=fields(cur)["qid"],any_tie=any_tie,shared=shared,
            missing=x["hist"][0]<199,accuracy=x["hist"][5],days=x["hist"][7]))
    base=candidates+[zero_gap(x) for x in candidates]
    a,b=np.split(frozen_pred(old,base),2)
    full=predict(base,model)
    c,e=np.split(full["base"],2)
    for i,r in enumerate(contexts):
        r.update(cut=a[i],sensitive=b[i],adjusted=select(a[i],b[i],r["shared"]),
                 any_clock=select(a[i],b[i],r["any_tie"]),size_only=select(a[i],b[i],r["missing"]),
                 refit=c[i],refit_adj=select(c[i],e[i],r["shared"]))
        assert r["any_clock"]==r["size_only"] and r["any_tie"]==r["missing"]
    lines(out/"blind.jsonl",contexts)
    dump(out/"lock.json",{str(f):data.digest(f) for f in [out/"blind.jsonl",out.parent/"时钟歧义.md",Path(__file__),oldfile,d/"model.joblib"]})
    print(len(contexts),sum(t["shared"] for t in contexts),sum(t["cut"]!=t["adjusted"] for t in contexts))


if __name__=="__main__":
    start(run)
