"""Offline integrity checks against the actual GPU packages. No calls or parameter updates."""
from .common import *
from statistics import mean
import tarfile,hashlib,sys
from collections import Counter

def validate_input(job):
    spec=read(job/"config.json")
    members={}
    with tarfile.open(job/"input.tgz") as f:
        for item in f:
            assert item.isfile()
            with f.extractfile(item) as stream:
                members[item.name]=hashlib.file_digest(stream,"sha256").hexdigest()
    assert members.pop("run.sh")==sha(job/"run.sh")
    assert members==spec["files"]
    assert spec["flags"]==0x08000000 and spec["hidden"]
    return members

def audit(tag,variant,baseline):
    first=tag in ("v4val01","aval01")
    is_v=variant=="V4"
    n=420 if is_v else 128
    d=dataset(variant)
    z=V4 if tag=="v4val01" else A if tag=="aval01" else R/(tag+"_formal/result")
    users=rows(d/"train.jsonl")
    public=rows(d/"dev.jsonl")
    history=rows(z/"rollouts.jsonl")
    steps=rows(z/"steps.jsonl")
    sig=sha(z/"adapter/adapter_model.safetensors")
    val=read(R/tag/"verified.json")
    assert val["adapter"]==sig and val["frozen"] and val["receipt"]["updates"]==0
    assert len(users)==len(history)==n and len(steps)==n//4 and len(public)==140
    assert len(set(x["id"] for x in users+public))==n+140
    result=dict(variant=variant,tag=tag,adapter=sig,n=n,dev=140,updates=len(steps),
        supervised_tokens=sum(len(t["target"]) for t in users),min_grad=min(k["grad"] for k in steps),base=BASE,
        shift_start="last prompt token",direct_positions=0,eos_gradients=0,
        train=sha(d/"train.jsonl"),public=sha(d/"dev.jsonl"),steps=sha(z/"steps.jsonl"),rollouts=sha(z/"rollouts.jsonl"))
    assert all(set(t)=={"id","prediction","public","prompt"} for t in public)
    assert all(x["target"][-1]==151645 and not set(x["target"][:-1])&{151643,151644,151645} for x in users)
    assert result["min_grad"]>0
    for i,(x,a) in enumerate(zip(users,history,strict=True)):
        assert x["id"]==a["id"] and x["prompt"]==a["prompt"]
        assert x["target"]==a["gold" if first and not is_v else "tokens"]
        if first and is_v:
            assert x["content"]+"<|im_end|>"==a["response"]
            if i%4:continue
            g=steps[i//4]["direct_grad"]
        elif first:
            assert a["ce_weight"]==1 and a["kl_weight"]==0 and a["kl"] is None and all(a["keep"]) and a["teacher"] is None
            assert a["input_shift_verified"] and a["student_offset"]==len(x["prompt"])-1
            assert a["loss"]==a["ce"]
            g=a["ce_gradient"]
        else:
            assert a["offset"]==len(x["prompt"])-1 and a["eos"]==151645
            assert abs(a["loss"]-mean(a["position_ce"]))<2e-5
            assert a["step"]==i//4+1
            g=a["grad"]
        assert len(g)==len(x["target"]) and g[-1]>0
        result["direct_positions"]+=len(g)
        result["eos_gradients"]+=1
    if first:
        report=read(V/"release01/verified.json" if is_v else A.parent/"verified.json")
        assert report["adapter"]==sig
        assert all(x["updated"] and x["logit_delta"]>0 for x in steps)
        if is_v:
            # The original V4 job saved parameter deltas at step 1 and output deltas at every step.
            assert steps[0]["lora_delta"]>0 and report["norm"]>0
            assert all(x["base_equal"] and x["active_groups"]==4 and min(x["direct_grad"])>0 for x in steps)
            assert report["layers"]==196 and report["samples"]==420 and report["tokens"]==result["supervised_tokens"]
            result.update(layers=196,parent=BASE,first_parameter_delta=steps[0]["lora_delta"],norm=report["norm"])
        else:
            assert report["modules"]==196 and report["kl_tokens"]==0 and report["ce_tokens"]==result["supervised_tokens"]
            assert all(x["lr"]==5e-5 and x["examples"]==4 for x in steps)
            result.update(layers=196,parent=report["parent"])
    else:
        job=z.parent
        warm=R/(tag+"_smoke")
        verified=read(job/"verified.json")
        assert verified==val["train_receipt"]
        short=read(warm/"verified.json")
        inputs=validate_input(job)
        mini=validate_input(warm)
        assert set(inputs)==set(mini)=={"config.json","train.py","evaluate.py","train.jsonl","dev.jsonl"}
        assert inputs["train.py"]==mini["train.py"] and inputs["evaluate.py"]==mini["evaluate.py"]
        assert inputs["train.jsonl"]==result["train"] and inputs["dev.jsonl"]==result["public"]
        assert rows(R/(tag+"_smoke_input/train.jsonl"))==users[:4] and rows(R/(tag+"_smoke_input/dev.jsonl"))==public[:4]
        expected=read(R/baseline/"verified.json")
        assert expected["adapter"]==short["parent"]==verified["parent"]
        tr=read(z/"training.json")
        assert tr["first"]==short["first"]==verified["first"]!=tr["init"]==expected["receipt"]["fingerprint"]
        assert tr["final"]==val["receipt"]["fingerprint"] and tr["reload"] and tr["saved"]==sig
        assert short["updates"]==1 and short["fit"]==4 and short["dev"]==4 and short["empty"]==0
        assert sha(z/"responses.jsonl")==verified["outputs"]
        assert all(t["lr"]==5e-5 and t["step"]==i+1 and t["seed"]==42+4*i and t["base_unchanged"] for i,t in enumerate(steps))
        for i,t in enumerate(steps):
            b=history[i*4:i*4+4]
            assert t["ids"]==[x["id"] for x in b] and abs(t["loss"]-mean(x["loss"] for x in b))<1e-6
        checks=rows(warm/"result/shift.jsonl")
        assert len(checks)==4 and all(t["correct_tv"]<.05 and t["off_by_one_tv"]>t["correct_tv"]+.2 for t in checks)
        if variant in ["M","V4"]:
            assert inputs["train.py"]=="db27592f49cfdf7f0fe49a504bc4d947c71aeb9846d25fefc8dd71fb20e3f439"
            assert checks==rows(z/"shift.jsonl")
        assert verified["layers"]==196 and verified["delta"]>0
        result.update(parent=verified["parent"],trainer=inputs["train.py"],validation=val["source"],
            first_match=True,shift_max=max(t["correct_tv"] for t in checks),wrong_shift_min=min(t["off_by_one_tv"] for t in checks),
            layers=verified["layers"],effective_delta=verified["delta"],grad_rel_error=verified["error"],nonzero=verified["nonzero"],
            train_seconds=tr["seconds"],train_and_generate=verified["elapsed"],readout=verified["outputs"])
    print(tag,n,len(steps),result["direct_positions"],result["eos_gradients"],sig[:8],flush=True)
    return result

def run(out,extra):
    stats={}
    for arm,first in [("V4","v4val01"),("A","aval01")]:
        stats[first]=audit(first,arm,None)
        cur=first
        for tag in extra:
            if not tag.startswith(arm.lower()):continue
            stats[tag]=audit(tag,arm,cur)
            cur=tag
    if "mix01" in extra:
        assert read(R/"mix01_initial/verified.json")["adapter"]==V4_SHA
        stats["mix01"]=audit("mix01","M","mix01_initial")
    assert len(stats)==len(extra)+2
    dump(out/"verified.json",dict(reviewer="Codex",runs=stats,source=sha(Path(__file__)),calls=0))
if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2:])
