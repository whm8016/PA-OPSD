"""Compare every returned full student to the same archived SFT420 parent on CPU."""
import argparse
import math
from pathlib import Path
import shutil
import traceback

import numpy as np
from safetensors import safe_open

from ..tutor_harness20 import BASE, LOSS, O, PANEL, PINS, dump, lines, read, rows, sha
from ..tutor_harness20.__main__ import log
from ..tutor_harness20.weights_review import PARENT, effective
from ..tutor_agree20 import freeze, signed, stage
from ..tutor_agree20.review import chain

ROOT=O/"tutor_weights20_20261220_r1"
HERE=Path(__file__)
SOURCE=HERE.parents[1]/"tutor_harness20/weights_review.py"
PRIMARY="158ff5eaa0ff3d65b920f9b888d6aeeee5111903d1ecd1ab6c2813eb6c2f320a"
GROUPS=tuple("b0 b1 b2 b3 b4 b5 b6 b7 b8 r0 r1 always live mask placebo select brief".split())
FILE="adapter_model.safetensors"


def settings(path):
    cfg=read(path/"adapter_config.json")
    assert cfg["r"]==8 and cfg["lora_alpha"]==16 and cfg["peft_type"]=="LORA"
    assert not cfg["use_rslora"] and not cfg["use_dora"] and not cfg["rank_pattern"] and not cfg["alpha_pattern"]
    return (sorted(cfg["target_modules"]),cfg["r"],cfg["lora_alpha"],cfg["fan_in_fan_out"])


def tensor(f,key):
    assert f.get_slice(key).get_dtype()=="F32"
    z=f.get_tensor(key).astype(np.float64)
    assert np.isfinite(z).all() and z.ndim==2
    return z


def matrix_pair(f,projection):
    a,b=(tensor(f,projection+".lora_"+name+".weight") for name in ("A","B"))
    assert a.shape[0]==b.shape[1]==8
    return a,b


def projection_report(student,parent,reported):
    assert student.keys()==parent.keys() and len(student.keys())==392
    names=sorted({k.rsplit(".lora_",1)[0] for k in parent.keys()})
    assert len(names)==196 and set(names)==set(reported)
    out=[]
    for name in names:
        a,b=matrix_pair(student,name)
        aa,bb=matrix_pair(parent,name)
        assert a.shape==aa.shape and b.shape==bb.shape
        v=effective(a,b,aa,bb,2)
        expected=reported[name]["frobenius"]
        assert math.isfinite(v) and v>0 and math.isclose(v,expected,rel_tol=2e-8,abs_tol=1e-11)
        na=int(np.count_nonzero(a!=aa)); nb=int(np.count_nonzero(b!=bb))
        out.append(dict(projection=name,shape_a=list(a.shape),shape_b=list(b.shape),
                        a_changed=na,b_changed=nb,size=a.size+b.size,
                        raw_squared=float(np.square(a-aa).sum()+np.square(b-bb).sum()),
                        effective_l2=v,reported=expected,abs_error=abs(v-expected)))
    return out


def summarise(details):
    return dict(projections=len(details),
                tensors=sum(int(m["a_changed"]>0)+int(m["b_changed"]>0) for m in details),
                scalars=sum(m["size"] for m in details),
                changed=sum(m["a_changed"]+m["b_changed"] for m in details),
                raw_l2=math.sqrt(math.fsum(m["raw_squared"] for m in details)),
                effective_l2=math.sqrt(math.fsum(m["effective_l2"]**2 for m in details)),
                max_abs_error=max(m["abs_error"] for m in details))


def check(path,group,ref,dev):
    verified=read(path/"verified.json")
    ret=read(path/"returned.json")
    assert verified.get("passed",verified.get("ok")) is True and ret["exit"]==0
    assert sha(path/"return.tar")==ret["archive"]
    assert all(sha(path/f)==h for f,h in ret["files"].items())
    b=read(path/"payload/bind.json")
    assert all(sha(path/"payload"/f)==h for f,h in b["sha"].items())
    assert (b.get("key") or b.get("treatment") or b.get("arm"))==group
    m=read(path/"result/done.json")
    w=path/"result/adapter"
    result=sha(w/FILE)
    assert result==ret["files"]["result/adapter/"+FILE]
    assert settings(w)==settings(PARENT)
    assert b["parent"]==BASE==m["teacher"] and not b["smoke"] and not m["smoke"]
    assert verified["steps"]==m["steps"]==32 and m["params"]==392
    if group in ("always","live"):
        assert b["student_sha"]==m["student"]==BASE and verified["student"]=="sft420"
        assert m["bind"]==sha(path/"payload/bind.json")
    else:
        assert verified["student"]==result
    seed=314 if group in ("r0","r1") else 42
    assert m["seed"]==seed
    fit=rows(path/"payload/fit.jsonl")
    rollout=rows(path/"result/rollouts.jsonl")
    predictions=rows(path/"result/responses.jsonl")
    assert [x["id"] for x in fit]==[x["id"] for x in rollout]==read(PANEL)["fit"]
    assert [x["id"] for x in predictions]==read(PANEL)["dev"]
    assert len(rollout)==128 and len(predictions)==140
    assert all((r["prompt"],r["gold"])==(x["prompt"],x["gold"]) for r,x in zip(rollout,ref,strict=True))
    assert all((r["prompt"],r["prediction"])==(x["prompt"],x["prediction"]) for r,x in zip(predictions,dev,strict=True))
    sup=rows(path/"result/supervision.jsonl")
    steps=rows(path/"result/steps.jsonl")
    assert len(sup)==len(steps)==32
    for i,(s,t) in enumerate(zip(sup,steps,strict=True),1):
        assert s["step"]==s["number"]==t["batch"]==i and s["seed"]==seed+(i-1)*4
        assert s["deterministic"] and s["student_tensors"]==392 and s["teacher_gradients"]==0
        assert t["base_equal"] and t["updated"] and s["batch"]==4 and s["lr"]==5e-5
        assert all(math.isfinite(x) and x>0 for x in (s["student_change"],s["ce_norm"],s["kd_norm"],t["logit_delta"],t["grad"]))
    with safe_open(w/FILE,framework="np") as child,safe_open(PARENT/FILE,framework="np") as base:
        details=projection_report(child,base,m["norms"])
    stats=summarise(details)
    assert stats["scalars"]==20185088 and stats["projections"]==196
    if "effective_l2" in verified:
        assert math.isclose(stats["effective_l2"],verified["effective_l2"],rel_tol=2e-8)
    info=dict(group=group,seed=seed,method=b["method"],source=path.as_posix(),
              sha=result,archive=ret["archive"],verified=sha(path/"verified.json"),returned=sha(path/"returned.json"),
              bind=sha(path/"payload/bind.json"),done=sha(path/"result/done.json"),
              steps=32,training=128,deployment=140,min_ce=min(x["ce_norm"] for x in sup),
              min_kd=min(x["kd_norm"] for x in sup),min_step_change=min(x["student_change"] for x in sup),
              teacher_nonzero_gradients=sum(x["teacher_gradients"] for x in sup),
              teacher_equal_steps=sum(x["base_equal"] for x in steps),**stats)
    return info,details


def run(dest):
    from ..tutor_loss20.history_review import JOBS
    assert sha(PARENT/FILE)==BASE and sha(PANEL)==PINS[PANEL]
    assert sha(stage("lock06")/"locked.json")==PRIMARY
    assert chain("lock06",True)[2]==set(GROUPS)|{"sft"}
    assert len(GROUPS)==17 and set(GROUPS)<=JOBS.keys()
    assert len(set(read(PANEL)["fit"]))==128 and len(set(read(PANEL)["dev"]))==140
    assert not set(read(PANEL)["fit"])&set(read(PANEL)["dev"])
    ref=rows(LOSS/"b0_fit01/result/rollouts.jsonl")
    dev=rows(LOSS/"b0_fit01/result/responses.jsonl")
    header=dict(parent=BASE,parent_path=PARENT.as_posix(),sample=sha(PANEL),primary=PRIMARY,
                groups={k:JOBS[k].as_posix() for k in GROUPS},new_training=0,gpu=0,api=0)
    dump(dest/"plan.json",header)
    group_summary=[]
    files=["plan.json","__main__.py","weights_review.py"]
    for group in GROUPS:
        summary,details=check(JOBS[group],group,ref,dev)
        lines(dest/(group+".jsonl"),details)
        files.append(group+".jsonl")
        group_summary.append(summary)
        log(dest,"group_checked",group=group,adapter=summary["sha"])
        print(group,summary["tensors"],summary["changed"],summary["raw_l2"],summary["effective_l2"],summary["max_abs_error"],flush=True)
    assert len({m["sha"] for m in group_summary})==len(GROUPS)
    lines(dest/"summary.jsonl",group_summary)
    files.append("summary.jsonl")
    receipt=freeze(dest,"complete.json",files,**header)
    signed(dest,"complete.json")
    print(receipt)


def main():
    if not __debug__: raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("stage")
    out=ROOT/stage(p.parse_args().stage).name
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(HERE,out/"__main__.py")
    shutil.copyfile(SOURCE,out/"weights_review.py")
    log(out,"start")
    try:
        run(out)
        log(out,"done")
    except BaseException as err:
        log(out,"failed",error=type(err).__name__,trace=traceback.format_tb(err.__traceback__))
        raise

if __name__=="__main__":
    main()
