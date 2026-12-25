"""Isolated short batch, full round, disk verification, independent evaluation."""
import sys,math
import numpy as np
from statistics import mean
from safetensors import safe_open
from .common import *
from .measure import measure,config

def trainer(variant):
    """Select the actual GPU-tested file. Never rewrite source code at launch."""
    if variant=="A":
        # Archived retain run, where deterministic mode is set during evaluate.init.
        source=R/"source02/train.py"
        digest="adc654efff3d8b3b085020d0fdcece887be6ddc204800af2dcdde6cd5db905fe"
    elif variant in ("V4","M"):
        source=SRC/"train.py"
        digest="db27592f49cfdf7f0fe49a504bc4d947c71aeb9846d25fefc8dd71fb20e3f439"
    else:
        raise ValueError(variant)
    if sha(source)!=digest:
        raise ValueError("Trainer differs from the validated file")
    return source

def changes(adapter,parent):
    result={}
    with safe_open(adapter/"adapter_model.safetensors",framework="np") as cur, safe_open(parent/"adapter_model.safetensors",framework="np") as ref:
        names=sorted(cur.keys())
        assert len(names)==392 and set(names)==set(ref.keys())
        for a in names:
            if not a.endswith(".lora_A.weight"):
                continue
            b=a.replace(".lora_A.",".lora_B.")
            u=np.concatenate([cur.get_tensor(a),ref.get_tensor(a)],axis=0).astype("float64")
            v=np.concatenate([cur.get_tensor(b),-ref.get_tensor(b)],axis=1).astype("float64")
            assert u.shape[0]==v.shape[1]==16
            result[a[:-len(".lora_A.weight")]]=2*math.sqrt(float(np.sum((u@u.T)*(v.T@v))))
    assert len(result)==196 and all(math.isfinite(x) and x>0 for x in result.values())
    return result

def verify(p,adapter,smoke):
    job=p.parent
    src=job.parent/(job.name+"_input")
    cfg=read(src/"config.json")
    tr,dv=rows(src/"train.jsonl"),rows(src/"dev.jsonl")
    rec=read(p/"training.json")
    meta=read(p/"receipt.json")
    assert sha(job/"return.tgz")==read(job/"transfer.json")["sha"]
    assert rec["pin"]==sha(adapter/"adapter_model.safetensors")==cfg["pin"]
    assert rec["saved"]==meta["saved"]==sha(p/"adapter/adapter_model.safetensors")
    assert rec["reload"] and rec["init"]!=rec["final"]==meta["final"] and rec["updates"]==len(tr)//4
    assert cfg["fingerprint"]==rec["init"]
    if smoke:
        checks=rows(p/"shift.jsonl")
        assert len(checks)==4 and all(z["correct_tv"]<0.05 and z["off_by_one_tv"]>z["correct_tv"]+.2 for z in checks)
    else:
        assert cfg["first"]==rec["first"]
    trace=rows(p/"rollouts.jsonl")
    st=rows(p/"steps.jsonl")
    assert len(st)==rec["updates"]
    for j,(x,z) in enumerate(zip(tr,trace,strict=True)):
        assert z["id"]==x["id"] and x["prompt"]==z["prompt"] and x["target"]==z["tokens"]
        assert z["offset"]==len(x["prompt"])-1 and z["tokens"][-1]==151645 and z["eos"]==151645
        assert len(z["grad"])==len(z["tokens"])==len(z["position_ce"]) and z["grad"][-1]>0 and z["direct_error"]<.012
        assert abs(mean(z["position_ce"])-z["loss"])<2e-5 and z["step"]==j//4+1
    for j,z in enumerate(st):
        q=trace[4*j:4*j+4]
        assert z["step"]==j+1 and z["lr"]==5e-5 and z["grad"]>0 and z["ids"]==[t["id"] for t in q]
        assert abs(z["loss"]-mean(t["loss"] for t in q))<1e-6 and z["base_unchanged"]
        assert z["lora_delta"]>0 and z["logits_delta"]>0
    diff=changes(p/"adapter",adapter)
    dump(job/"effective_updates.json",diff)
    predictions=rows(p/"responses.jsonl")
    assert len(predictions)==meta["responses"]==len(dv)
    for x,y in zip(dv,predictions,strict=True):
        assert all(x[k]==y[k] for k in ["id","prediction","prompt"])
        assert engine().decode(y["tokens"],skip_special_tokens=True)==y["content"]
        assert len(y["tokens"])<=384 and not set(y["tokens"][:-1])&EOS
        assert y["stopped"]==(y["tokens"][-1] in EOS) and (y["stopped"] or len(y["tokens"])==384)
    r=dict(first=rec["first"],parent=rec["pin"],adapter=rec["saved"],updates=len(st),steps=sha(p/"steps.jsonl"),
        layers=len(diff),delta=math.sqrt(sum(t*t for t in diff.values())),fit=len(tr),dev=len(dv),
        grad_min=min(z["grad"] for z in st),ce=mean(z["loss"] for z in st),tokens=sum(z["tokens"] for z in st),
        nonzero=sum(v>0 for z in trace for v in z["grad"]),error=max(z["direct_error"] for z in trace),
        empty=sum(not x["content"].strip() for x in predictions),truncated=sum(not x["stopped"] for x in predictions),
        outputs=sha(p/"responses.jsonl"),peak=rec["peak"],elapsed=meta["elapsed"])
    dump(job/"verified.json",r)
    print(r,flush=True)
    return r

def train(out,port,variant,adapter,initial,smoke,short=None):
    name=out.name+("_smoke" if smoke else "_formal")
    src=R/(name+"_input")
    src.mkdir()
    files=dataset(variant)
    report=read(files.parent/"verified.json")[variant]
    c=config(variant,adapter)
    assert c["pin"]==initial["adapter"] and initial["frozen"]
    training_file=trainer(variant)
    c.update(operation="train",smoke=smoke,entry=sha(training_file),fingerprint=initial["receipt"]["fingerprint"],files={})
    if not smoke:
        assert short["updates"]==1 and short["empty"]==0 and short["parent"]==c["pin"]
        c["first"]=short["first"]
    items={}
    for k in ["train.jsonl","dev.jsonl"]:
        assert sha(files/k)==report["hashes"][k]
        z=rows(files/k)
        save(src/k,z[:4] if smoke else z)
        c["files"][k]=sha(src/k)
        items[k]=src/k
    dump(src/"config.json",c)
    items.update({"config.json":src/"config.json","train.py":training_file,"evaluate.py":SRC/"evaluate.py"})
    cmd=ENV+f"{gpu.PY} -B -u train.py {gpu.BASE} {gpu.OLD} {remote(adapter)}"
    print("training",name,flush=True)
    dest=gpu.launch(port,name,items,cmd)
    return verify(dest,adapter,smoke)

def run(out,variant,port,initial,previous,mode):
    bind(port)
    adapter=previous/"adapter"
    val=read(initial/"verified.json")
    assert val["dev"]["n"]==140 and val["train"]["n"]==(420 if variant=="V4" else 128)
    if mode=="smoke":
        short=train(out,port,variant,adapter,val,True)
        dump(out/"verified.json",short)
        return
    if mode=="both":
        short=train(out,port,variant,adapter,val,True)
    else:
        short=read(R/mode/"verified.json")
        assert read(R/(mode+"_smoke/config.json"))["files"]["train.py"]==sha(trainer(variant))
        assert read(R/(mode+"_smoke/config.json"))["files"]["evaluate.py"]==sha(SRC/"evaluate.py")
    sample=R/((out.name if mode=="both" else mode)+"_smoke/result/responses.jsonl")
    assert sha(sample)==short["outputs"]
    labels=gold()
    predictions=rows(sample)
    assert len(predictions)==4 and all(x["content"].strip() and x["prediction"] in {z["diagnosis"] for z in labels.values()} for x in predictions)
    dump(out/"smoke_diagnosis.json",dict(n=4,correct=sum(labels[x["id"]]["diagnosis"]==x["prediction"] for x in predictions),
        calls=0,sha=sha(sample),scope="diagnosis only, external predictions"))
    result=train(out,port,variant,adapter,val,False,short)
    check=R/(out.name+"_val")
    check.mkdir()
    metrics=measure(check,port,variant,R/(out.name+"_formal/result/adapter"),False)
    assert metrics["adapter"]==result["adapter"]
    dump(out/"verified.json",dict(**metrics,train_receipt=result))
if __name__=="__main__":
    out,variant,port,first,prev,how=sys.argv[1:]
    previous={"V4":V4,"A":A}.get(prev,R/(prev+"_formal/result"))
    run(Path(out),variant,int(port),R/first,previous,how)
