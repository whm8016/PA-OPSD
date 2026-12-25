"""Read saved adapters in place. Reproduce SFT dev only once. No optimizer or API."""
import sys
import os
import hashlib
import json
import math
import time
from pathlib import Path
from zipfile import ZipFile
import torch


def read(name):
    return json.loads(Path(name).read_text("utf8"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def jobs(x):
    for group in ("orig", "swap"):
        if x[group] is None:
            continue
        for j,q in enumerate(x[group]["queries"]):
            yield group, j, x[group]["prompt"], q


def prepare(x,pad):
    # Right pad only AFTER the last queried input. There are no left pads.
    # At position len(prompt)+len(pre)-1 the next-token target is target[0].
    inputs=[]
    starts=[]
    for group,j,p,q in jobs(x):
        start=p+q["pre"]
        starts.append(len(start)-1)
        inputs.append(start+q.get("target",[])[:-1])
    longest=max(map(len,inputs))
    left=min(starts)
    out=[u+[pad]*(longest-len(u)) for u in inputs]
    assert longest<=32768 and len(inputs)<=19 and longest-left<32
    return out,starts,left


@torch.inference_mode()
def forward(net,dev,seq,left):
    x=torch.tensor(seq,dtype=torch.long,device=dev)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        arr=net(input_ids=x,logits_to_keep=x.shape[1]-left,use_cache=False).logits
    assert not arr.requires_grad and tuple(arr.shape)==(len(seq),x.shape[1]-left,152064)
    return arr


@torch.inference_mode()
def score(x,net,tr,dev,check):
    seq,starts,left=prepare(x,151645)
    z=forward(net,dev,seq,left)
    result=[]
    extracted={}
    worst=0.
    for i,(g,j,p,q) in enumerate(jobs(x)):
        pos=starts[i]-left
        target=q.get("target",[])
        raw=z[i,pos:pos+max(1,len(target))]
        assert len(raw)==max(1,len(target))
        data=raw.float().log_softmax(-1)
        if target:
            logs=[data[k,t].item() for k,t in enumerate(target)]
            assert all(math.isfinite(a) and a<=0 for a in logs)
            result.append(dict(group=g,index=j,logp=logs,p=math.exp(math.fsum(logs))))
            # Repeated prefixes in the very same tensor must predict the same branch.
            for k in range(len(target)):
                key=(g,q["key"],tuple(target[:k]))
                if key in extracted:
                    assert torch.equal(raw[k],extracted[key])
                else:
                    extracted[key]=raw[k]
        else:
            vals={k:data[0,t].item() for k,t in q["options"].items()}
            assert all(math.isfinite(v) and v<=0 for v in vals.values())
            result.append(dict(group=g,index=j,logp=vals,p={k:math.exp(u) for k,u in vals.items()}))
        if check:
            exact=tr.op.logits(net,p+q["pre"],target or [next(iter(q["options"].values()))])
            # Batch kernels may not round like the unpadded singleton. Guard shifts by
            # an independent, matching-shape replay below and log the singleton difference.
            assert exact.shape==raw.shape
            ratio=(raw.float()-exact.float()).norm().item()/max(1e-10,exact.float().norm().item())
            assert math.isfinite(ratio) and ratio<.055,ratio
            worst=max(worst,ratio)
    if check:
        again=[list(v) for v in seq]
        for i,k in enumerate(starts):
            again[i][k+1:]=[42]*(len(seq[i])-k-1)
        v=forward(net,dev,again,left)
        assert all(torch.equal(z[i,k-left],v[i,k-left]) for i,k in enumerate(starts))
        # For the complete citation also replace the token following each readout.
        for pos in range(1,max(len(q.get("target",[])) for _,j,p,q in jobs(x))):
            changed=[list(v) for v in seq]
            for i,k in enumerate(starts):
                cut=min(k+pos+1,len(seq[i]))
                changed[i][cut:]=[43]*(len(seq[i])-cut)
            temp=forward(net,dev,changed,left)
            assert all(torch.equal(z[i,k+pos-left],temp[i,k+pos-left]) for i,k in enumerate(starts) if k+pos<len(seq[i]))
    return dict(id=x["id"],results=result,checked=check,single_max_relative_difference=worst if check else None)


def load_weights(net,tr,warm,parent,v):
    from peft import set_peft_model_state_dict
    path=parent if v["key"]=="sft" else Path.cwd().parents[1] / v["project"] / v["stage"] / "result/adapter"
    assert sha(path/"adapter_model.safetensors")==v["sha"] and sha(path/"adapter_config.json")==v["config"]
    src=warm.weights(path)
    net.set_adapter("default")
    set_peft_model_state_dict(net,src,adapter_name="default")
    net.eval()
    check(net,src)
    return src


def check(net,src):
    count=0
    assert net.active_adapter=="default" and not net.training
    for n,p in net.named_parameters():
        assert p.grad is None
        if ".default." in n and ".lora_" in n:
            assert torch.equal(p.detach().cpu(),src[n.replace(".default.","." )])
            count+=1
    assert count==len(src)==392


@torch.inference_mode()
def reproduce(net,tr,tok,out,data):
    dev=[json.loads(l) for l in Path("dev.jsonl").read_text("utf8").splitlines()][:len(data)]
    assert len(dev)==len(data)
    net.eval()
    for i in range(0,len(data),12):
        batch=dev[i:i+12]
        ps=[tr.op.ids(tok,x["public"]) for x in batch]
        assert ps==[x["orig"]["prompt"] for x in data[i:i+12]]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            ss=tr.generate(net,ps,tok)
        for x,p,s in zip(batch,ps,ss,strict=True):
            tr.append(out/"responses.jsonl",dict(id=x["id"],prediction=x["prediction"],prompt=p,
                tokens=s,content=tok.decode(s,skip_special_tokens=True)))
        print("responses",i+len(batch),flush=True)


def main():
    start=time.time()
    out=Path("result")
    out.mkdir()
    cfg=read("bind.json")
    assert __debug__ and cfg["kind"]=="probe" and cfg["steps"]==0
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    for f,h in cfg["sha"].items():
        assert sha(f)==h
    with ZipFile("code.zip") as z:
        assert all(".." not in n and n.endswith(".py") and not n.startswith("/") for n in z.namelist())
        z.extractall()
    from transformers import AutoTokenizer
    from scripts.experiments.study_cards.plan_a import train as tr,warm
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from scripts.experiments.action_distillation.provenance import verified_base
    model,parent=map(Path,sys.argv[1:])
    assert warm.validate(parent)==cfg["parent"] and torch.cuda.is_bf16_supported()
    base=verified_base(Path("."),model)
    assert base["base_revision"]==cfg["revision"] and len(base["verified"])==9
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    assert tok.eos_token_id==151645
    data=[json.loads(l) for l in Path("panel.jsonl").read_text("utf-8").splitlines()]
    assert len(data)==140
    longest=max(data,key=lambda x:len(x["orig"]["prompt"])*sum(1 for _ in jobs(x)))
    if cfg["smoke"]:
        data=data[:4]
    for x in data:
        for which in ("orig","swap"):
            if x[which]:
                u=x[which]
                assert tr.op.ids(tok,u["public"])==u["prompt"]
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    net=tr.op.baseline.new_student(model)
    reduce_mlp_peak(net,training_only=True)
    warm.initialize(net,parent)
    warm.audit(net,parent,initial=True)
    dev=next(net.parameters()).device
    assert dev.type=="cuda"
    stamps=[]
    for v in cfg["arms"]:
        key=v["key"]
        src=load_weights(net,tr,warm,parent,v)
        if key=="sft":
            assert cfg["treatment"]=="initial"
            reproduce(net,tr,tok,out,data)
            check(net,src)
        if cfg["smoke"]:
            # Separate max-shape memory check. No scores kept or treated as a pilot effect.
            seq,_,left=prepare(longest,151645)
            assert len(seq)==19 and len(seq[0])>1000
            tmp=forward(net,dev,seq,left)
            assert torch.isfinite(tmp).all().item()
            print("peak-shape verification only",len(seq),len(seq[0]),left,flush=True)
            del tmp
        f=out/(key+".jsonl")
        with f.open("x",encoding="utf8") as w:
            for i,x in enumerate(data):
                ans=score(x,net,tr,dev,i==0)
                print(json.dumps(ans,allow_nan=False),file=w,flush=True)
                if i%20==0:
                    print(key,i,len(data),round(time.time()-start,1),flush=True)
        check(net,src)
        stamps.append(dict(key=key,adapter=v["sha"],file=sha(f),n=len(data)))
    meta=dict(api=0,steps=0,seed=42,arms=stamps,seconds=time.time()-start,gpu=torch.cuda.get_device_name(),
              torch=torch.__version__,peak=torch.cuda.max_memory_allocated(),evaluated=True,parameters_unchanged=True)
    (out/"done.json").write_text(json.dumps(meta,allow_nan=False),encoding="utf8")
    print(meta,flush=True)

if __name__=="__main__":
    main()
