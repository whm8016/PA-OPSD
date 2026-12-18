"""Standalone AutoDL worker. Offline generation only. No optimizer, train data labels or evaluation provider."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import traceback
import platform
import subprocess

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def save(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")

def read(p):return Path(p).read_text(encoding="utf8")
def load(p):return json.loads(read(p))

def verify_base(base,pin):
    sums={name:digest for digest,name in (s.split() for s in read("base.sha").splitlines())}
    assert sums==pin["verified"],(len(sums),[k for k,v in pin["verified"].items() if sums.get(k)!=v])
    assert all((base/k).is_file() and (base/k).stat().st_mtime_ns<Path("base.sha").stat().st_mtime_ns for k in sums)
    assert all(digest(base/k)==v for k,v in sums.items() if k.endswith(".json"))
    assert set(load(base/"model.safetensors.index.json")["weight_map"].values())=={k for k in sums if k.endswith(".safetensors")}
    return sums

def snapshot(net):
    m=hashlib.sha256()
    for name,p in sorted(net.named_parameters()):
        if ".lora_" in name:
            m.update(name.encode())
            m.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return m.hexdigest()

def run(out,mode,base,batch,pilot):
    assert __debug__ and mode in ("pilot","rest") and batch%4==0
    manifest=load("inputs.json")
    assert all(digest(path)==v for path,v in manifest["files"].items())
    assert digest(__file__)==manifest["worker"]
    if mode=="rest":
        done=load(Path(pilot)/"done.json")
        assert done["n"]==16 and done["input"]==digest("inputs.json") and done["unchanged"]
        assert done["response_sha"]==digest(Path(pilot)/"responses.jsonl")
    pin=load("pin.json")
    verify_base(base,pin)
    rows=[json.loads(s) for s in read(mode+".jsonl").splitlines()]
    assert len(rows)==(16 if mode=="pilot" else 168)
    assert len({(t["i"],t["order"],t["arm"]) for t in rows})==len(rows)
    assert all(set(t)=={"i","arm","order","prediction","public","prompt"} for t in rows)
    for j in range(0,len(rows),4):
        block=rows[j:j+4]
        assert len({(t["i"],t["order"]) for t in block})==1 and [t["arm"] for t in block]==["raw","math","own","swap"]
    save(out/"samples.json",[{k:r[k] for k in ("i","arm","order","prediction")} for r in rows])
    import torch,peft,transformers
    from safetensors.torch import load_file
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    transformers.set_seed(1218)
    tok=transformers.AutoTokenizer.from_pretrained(str(base),local_files_only=True)
    for r in rows:
        assert tok.apply_chat_template(r["public"],tokenize=True,add_generation_prompt=True)==r["prompt"]
    cfg=dict(seed=1218,pid=os.getpid(),gpu=torch.cuda.get_device_name(),platform=platform.platform(),
             python=sys.version,torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,
             stage=mode,batch=batch,bf16=True,attention="sdpa",max_new_tokens=192,do_sample=False,repetition_penalty=1.05,
             api=0,steps=0,input=digest("inputs.json"),worker=digest(__file__),base=pin,model_path=str(base),
             parent=digest("adapter_model.safetensors"),n=len(rows),length=[min(len(t["prompt"]) for t in rows),
             max(len(t["prompt"]) for t in rows)])
    save(out/"config.json",cfg)
    print("CHECKED",mode,len(rows),cfg["gpu"],cfg["length"],cfg["parent"],flush=True)
    b=transformers.AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,dtype=torch.bfloat16,
                                                       device_map={"":0},attn_implementation="sdpa")
    net=peft.PeftModel.from_pretrained(b,".",local_files_only=True,is_trainable=False)
    net.eval()
    net.requires_grad_(False)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    assert all(p.is_cuda for p in net.parameters())
    assert net.generation_config.repetition_penalty==1.05
    lora=load_file("adapter_model.safetensors",device="cpu")
    assert len(lora)==392
    for k,p in net.named_parameters():
        if ".lora_" in k:
            assert torch.equal(p.detach().cpu(),lora.pop(k.replace(".default.",".")))
    assert not lora
    active=[m for m in net.modules() if hasattr(m,"lora_A") and "default" in m.lora_A]
    assert len(active)==196 and all(not m.disable_adapters and m.scaling["default"]==2 for m in active)
    versions={k:(p.data_ptr(),p._version) for k,p in net.named_parameters()}
    before=snapshot(net)
    generated=0
    stop=set(net.generation_config.eos_token_id if isinstance(net.generation_config.eos_token_id,list) else [net.generation_config.eos_token_id])
    assert 151645 in stop
    save(out/"freeze.json",dict(sha=before,lora_tensors=392,modules=len(active),trainable=0,stop=sorted(stop)))
    with (out/"responses.jsonl").open("x",encoding="utf8") as fp:
        for off in range(0,len(rows),batch):
            group=rows[off:off+batch]
            width=max(len(r["prompt"]) for r in group)
            ids=torch.full((len(group),width),tok.eos_token_id,dtype=torch.long,device="cuda")
            mask=torch.zeros_like(ids)
            for j,r in enumerate(group):
                n=len(r["prompt"])
                ids[j,-n:]=ids.new_tensor(r["prompt"])
                mask[j,-n:]=1
            assert width+192<=net.config.max_position_embeddings
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                seq=net.generate(input_ids=ids,attention_mask=mask,max_new_tokens=192,use_cache=True,
                                 do_sample=False,pad_token_id=tok.eos_token_id,repetition_penalty=1.05)
            assert torch.equal(seq[:,:width],ids)
            for r,arr in zip(group,seq[:,width:].tolist(),strict=True):
                arr=arr[:next((i+1 for i,z in enumerate(arr) if z in stop),len(arr))]
                obj={k:r[k] for k in ("i","order","arm","prediction")}
                obj.update(prompt=r["prompt"],pad=width-len(r["prompt"]),tokens=arr,content=tok.decode(arr,skip_special_tokens=True),
                           ended=bool(arr and arr[-1] in stop),batch=off//batch)
                print(json.dumps(obj,ensure_ascii=False),file=fp,flush=True)
                generated+=1
            assert versions=={k:(p.data_ptr(),p._version) for k,p in net.named_parameters() if p.grad is None}
            print("GENERATED",generated,len(rows),time.time(),torch.cuda.max_memory_allocated(),flush=True)
    assert generated==len(rows) and before==snapshot(net) and cfg["parent"]==digest("adapter_model.safetensors")
    save(out/"done.json",dict(n=generated,input=digest("inputs.json"),unchanged=True,lora_before=before,lora_after=snapshot(net),
         gradients=0,steps=0,api=0,response_sha=digest(out/"responses.jsonl"),max_allocated=torch.cuda.max_memory_allocated()))
    print("COMPLETE",mode,generated,flush=True)

if __name__=="__main__":
    out=Path(sys.argv[1])
    out.mkdir()
    start=time.time()
    save(out/"status.json",dict(start=start,status="running"))
    try:
        run(out,sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]),sys.argv[5] if len(sys.argv)>5 else None)
    except BaseException:
        save(out/"status.json",dict(start=start,finish=time.time(),status="failed",trace=traceback.format_exc()))
        raise
    save(out/"status.json",dict(start=start,finish=time.time(),status="done"))
