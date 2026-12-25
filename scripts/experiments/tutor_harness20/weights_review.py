"""Recompute the effective LoRA movement independently from downloaded F32 tensors."""
import argparse
from contextlib import ExitStack
from itertools import combinations
import math
from pathlib import Path
import shutil
import traceback

import numpy as np
from safetensors import safe_open

from . import BASE,O,ROOT,LOSS,dump,lines,read,sha
from .__main__ import log,stage
from .fit_review import DIRS

PARENT=O/"matched420_bupt_20261215_r1/sft420/adapter"
SMALL={"joint":LOSS/"b0_smoke04","select":ROOT/"select_smoke01","brief":ROOT/"brief_smoke01"}


def effective(a,b,aa,bb,scale):
    # (BA - B0 A0) = (B-B0) A + B0 (A-A0). The two bases are small, even for MLP projections.
    u=np.column_stack((b-bb,bb))
    v=np.concatenate((a,a-aa),axis=0)
    return abs(scale)*math.sqrt(float(np.einsum("ij,ij->",u.T@u,v@v.T)))


def compare(dirs,smoke):
    folders={"parent":PARENT,**{k:v/"result/adapter" for k,v in dirs.items()}}
    hashes={k:sha(p/"adapter_model.safetensors") for k,p in folders.items()}
    assert hashes["parent"]==BASE
    for k,p in folders.items():
        cfg=read(p/"adapter_config.json")
        assert (cfg["r"],cfg["lora_alpha"])==(8,16)
        assert not cfg["use_dora"] and not cfg["use_rslora"] and not cfg["rank_pattern"] and not cfg["alpha_pattern"]
        if k!="parent": assert hashes[k]==read(dirs[k]/"verified.json")["student"]
    reported={k:read(p/"result/done.json")["norms"] for k,p in dirs.items()}
    detail=[]
    with ExitStack() as stack:
        data={k:stack.enter_context(safe_open(p/"adapter_model.safetensors",framework="np")) for k,p in folders.items()}
        keys=data["parent"].keys()
        assert len(keys)==392 and all(t.keys()==keys for t in data.values())
        bases=sorted({s.rsplit(".lora_",1)[0] for s in keys})
        assert len(bases)==196
        for name in bases:
            arrays={k:tuple(handle.get_tensor(name+".lora_"+suffix+".weight").astype(np.float64) for suffix in ("A","B")) for k,handle in data.items()}
            for x,y in combinations(arrays,2):
                aa,bb=arrays[x]
                a,b=arrays[y]
                raw=float(np.square(a-aa).sum()+np.square(b-bb).sum())
                change=effective(a,b,aa,bb,2)
                measured=reported[y][name]["frobenius"] if x=="parent" else None
                if measured is not None:
                    assert math.isclose(measured,change,rel_tol=2e-8,abs_tol=1e-11)
                detail.append(dict(scope="smoke" if smoke else "full",base=x,other=y,projection=name,
                    size=a.size+b.size,changed=int(np.count_nonzero(a!=aa)+np.count_nonzero(b!=bb)),
                    tensors=int(not np.array_equal(a,aa))+int(not np.array_equal(b,bb)),raw_squared=raw,
                    frobenius=change,reported=measured))
    out={}
    for x,y in combinations(folders,2):
        pair=[s for s in detail if (s["base"],s["other"])==(x,y)]
        delta=[abs(r["frobenius"]-r["reported"]) for r in pair if r["reported"] is not None]
        out[y+"-"+x]=dict(effective_l2=math.sqrt(math.fsum(x["frobenius"]**2 for x in pair)),
            parameters=sum(x["size"] for x in pair),parameters_differing=sum(x["changed"] for x in pair),
            tensors_differing=sum(x["tensors"] for x in pair),
            effective_differing=sum(x["frobenius"]>0 for x in pair),
            raw_l2=math.sqrt(math.fsum(x["raw_squared"] for x in pair)),
            largest_abs_error=max(delta) if delta else None)
        assert out[y+"-"+x]["parameters"]==20185088
    return detail,dict(files=hashes,summary=out)


def run(dest):
    small,x=compare(SMALL,True)
    large,y=compare(DIRS,False)
    dump(dest/"summary.json",dict(smoke=x,full=y,api=0,training=0,extra_gpu=0))
    lines(dest/"projections.jsonl",small+large)
    dump(dest/"complete.json",dict(sha={k:sha(dest/k) for k in ("weights_review.py","summary.json","projections.jsonl")}))
    print(y["summary"])


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("stage")
    dest=stage(p.parse_args().stage)
    dest.mkdir(exist_ok=False)
    shutil.copyfile(Path(__file__),dest/"weights_review.py")
    log(dest,"start")
    try:
        run(dest)
        log(dest,"done")
    except BaseException as err:
        log(dest,"failed",reason=type(err).__name__,trace=traceback.format_tb(err.__traceback__))
        raise
