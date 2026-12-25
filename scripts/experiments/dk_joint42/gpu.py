"""GPU-only entry. The student restarts from joint-42. The self-teacher stays at SFT420."""
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path
import torch
from peft import set_peft_model_state_dict
from transformers import AutoTokenizer

def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def read(k):
    return [json.loads(l) for l in Path(k+".jsonl").read_text("utf8").splitlines()]

out=Path("result")
out.mkdir()
cfg=json.loads(Path("bind.json").read_text("utf8"))
for name,h in cfg["sha"].items():
    assert sha(name)==h
with zipfile.ZipFile("code.zip") as z:
    assert all(".." not in n and n.endswith(".py") and not n.startswith("/") for n in z.namelist())
    z.extractall()

import learn
from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
from scripts.experiments.study_cards.plan_a import train as tr, warm

model,teacher,student=map(Path,sys.argv[1:])
assert warm.validate(teacher)==cfg["teacher"] and torch.cuda.is_bf16_supported()
assert sha(student/"adapter_model.safetensors")==cfg["start"]!=cfg["teacher"]
assert sha(student/"adapter_config.json")==cfg["config"]
torch.manual_seed(42)
tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
net=tr.op.baseline.new_student(model)
reduce_mlp_peak(net,training_only=True)
warm.initialize(net,teacher)
for m in net.modules():
    if isinstance(m,torch.nn.Dropout):
        m.p=0
warm.audit(net,teacher,initial=True)
initial=warm.weights(student)
set_peft_model_state_dict(net,initial,adapter_name="default")
params=[p for p in net.parameters() if p.requires_grad]
assert len(params)==len(initial)==392
anchor=warm.weights(teacher)
assert anchor.keys()==initial.keys() and all(not torch.equal(anchor[k],v) for k,v in initial.items())
del anchor

@torch.no_grad()
def audit(before):
    assert net.active_adapter=="default"
    seen={}
    for n,p in net.named_parameters():
        if ".default." in n and ".lora_" in n:
            assert p.requires_grad
            key=n.replace(".default.",".")
            seen[key]=p.cpu()
            assert torch.equal(seen[key],initial[key])==before, key
        else:
            assert not p.requires_grad and p.grad is None
    assert seen.keys()==initial.keys()
    norms={}
    if not before:
        for k,v in seen.items():
            if ".lora_A." in k:
                b=k.replace(".lora_A.",".lora_B.")
                delta=warm.change(v,seen[b],initial[k],initial[b],2)
                assert 0<delta<float("inf")
                norms[k.split(".lora_A.")[0]]=dict(frobenius=delta)
        assert len(norms)==196
    return norms

@torch.inference_mode()
def generate(dev,label):
    net.eval()
    for i in range(0,len(dev),4):
        batch=dev[i:i+4]
        ps=[tr.op.ids(tok,x["public"]) for x in batch]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            ss=tr.generate(net,ps,tok)
        for x,p,s in zip(batch,ps,ss,strict=True):
            tr.append(out/(label+".jsonl"),dict(id=x["id"],prediction=x["prediction"],prompt=p,
                tokens=s,content=tok.decode(s,skip_special_tokens=True)))
        print(label,i+len(batch),round(time.time()-start,1),flush=True)

start=time.time()
audit(True)
arm,smoke=cfg["arm"],cfg["smoke"]
assert arm in ("a","b") and type(smoke) is bool
fit,dev=read("fit"),read("dev")
assert len(fit)==128 and len(dev)==140 and all(set(x)=={"id","prediction","public"} for x in dev)
assert not {x["id"] for x in fit}&{x["id"] for x in dev}
if smoke:
    fit,dev=fit[:4],dev[:4]
    generate(dev,"before")
    audit(True)
opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
for i in range(0,len(fit),4):
    torch.manual_seed(42+i)
    learn.step(net,tok,fit[i:i+4],"uniform",opt,params,out,i//4+1)
    assert all(opt.state[p]["step"].item()==i//4+1 for p in params)
    print(arm,i+4,i//4+1,round(time.time()-start,1),flush=True)
norms=audit(False)
warm.audit(net,teacher,initial=False)
net.eval()
net.save_pretrained(out/"adapter",selected_adapters=["default"])
saved=warm.weights(out/"adapter")
assert saved.keys()==initial.keys()
for n,p in net.named_parameters():
    if p.requires_grad:
        assert torch.equal(p.detach().cpu(),saved[n.replace(".default.",".")])
with torch.no_grad():
    p=tr.op.ids(tok,fit[0]["public"])
    seq=read("result/rollouts")[0]["tokens"]
    before=tr.op.logits(net,p,seq)
    net.load_adapter(out/"adapter",adapter_name="test")
    net.set_adapter("test")
    net.eval()
    assert torch.equal(before,tr.op.logits(net,p,seq))
generate(dev,"responses")
done=dict(arm=arm,smoke=smoke,steps=len(fit)//4,params=len(params),teacher=warm.validate(teacher),
          parent=sha(student/"adapter_model.safetensors"),student=sha(out/"adapter/adapter_model.safetensors"),
          norms=norms,peak=torch.cuda.max_memory_allocated(),seconds=time.time()-start,
          lr=opt.param_groups[0]["lr"],weight_decay=opt.param_groups[0]["weight_decay"],
          stops=net.generation_config.eos_token_id,tokenizer_eos=tok.eos_token_id,
          gpu=torch.cuda.get_device_name(),torch=torch.__version__,seed=42,reload=True)
assert done["parent"]==cfg["start"]
(out/"done.json").write_text(json.dumps(done,allow_nan=False))
