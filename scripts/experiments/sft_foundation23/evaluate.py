"""GPU only. Teacher-forced validation, separate process from training and free generation."""
from pathlib import Path
import sys,os,time,json,hashlib,inspect
import torch
from transformers import AutoTokenizer
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from scripts.experiments.study_cards.plan_a.train import op, data
from scripts.experiments.action_distillation.mlp import reduce_mlp_peak

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fingerprint(model):
    h=hashlib.sha256()
    n=0
    for k,p in model.named_parameters():
        if "lora_" in k:
            h.update(k.encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            n+=p.numel()
    assert n==20185088
    return h.hexdigest()

def init(cfg,base,old,adapter,train):
    assert __debug__ and os.environ["AUTO_POWEROFF"]=="0" and torch.cuda.is_bf16_supported()
    assert cfg["base"]==op.verified_base(old/"pin",base)["base_revision"]
    assert sha(Path(inspect.getfile(op)))=="54296032c86c7c957e163a6441c6f2d1b4f7bd806c267afaa763860ace08f260"
    assert sha(Path(inspect.getfile(op.baseline.new_student)))=="7549d55df28b7560a03c6f229ae085a33cacb67c874905643941800f8ab1565a"
    assert sha(Path("evaluate.py"))==cfg["evaluate"]
    assert sha(adapter/"adapter_model.safetensors")==cfg["pin"]
    assert sha(adapter/"adapter_config.json")==cfg["peft"]
    torch.manual_seed(42)
    if cfg["variant"]=="A":
        torch.use_deterministic_algorithms(True)
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    net=op.baseline.new_student(base)
    reduce_mlp_peak(net,training_only=cfg["variant"]=="A")
    saved=load_file(str(adapter/"adapter_model.safetensors"))
    set_peft_model_state_dict(net,saved,adapter_name="default")
    for k,p in net.named_parameters():
        if p.requires_grad:
            assert "lora_" in k and ".default." in k
            assert torch.equal(p.detach().cpu(),saved.pop(k.replace(".default.", ".")))
    assert not saved and net.active_adapter=="default"
    for mod in net.modules():
        if isinstance(mod,torch.nn.Dropout):
            mod.p=0.
    if not train:
        net.requires_grad_(False)
    net.eval()
    assert tok.eos_token_id==151645 and set(net.generation_config.eos_token_id)=={151645,151643}
    return net,tok

def pair(tok,row):
    p=op.ids(tok,row["public"])
    y=tok.encode(row["content"],add_special_tokens=False)+[tok.eos_token_id]
    assert len(y)>1 and len(p)+len(y)<=32768 and not {151643,151644,151645}.intersection(y[:-1])
    assert row["prompt"]==p and row["target"]==y
    return p,y

def append(path,obj):
    with path.open("a",encoding="utf8") as f:
        print(json.dumps(obj,ensure_ascii=False,allow_nan=False),file=f)

@torch.no_grad()
def main():
    base,old,adapter=map(Path,sys.argv[1:])
    cfg=json.loads(Path("config.json").read_text())
    assert cfg["operation"]=="eval" and cfg["input"]==sha(Path("check.jsonl"))
    out=Path("result")
    out.mkdir()
    net,tok=init(cfg,base,old,adapter,False)
    initial=fingerprint(net)
    assert all(not p.requires_grad for p in net.parameters())
    items=data.read_jsonl(Path("check.jsonl"))
    assert len(items)==cfg["n_train"]+cfg["n_dev"]==len({a["id"] for a in items})
    start=time.time()
    for j,row in enumerate(items):
        assert row["split"]==("train" if j<cfg["n_train"] else "dev")
        p,y=pair(tok,row)
        z=op.logits(net,p,y)
        assert not z.requires_grad and len(z)==len(y)
        target=torch.tensor(y,device=z.device)
        ce=torch.nn.functional.cross_entropy(z.float(),target,reduction="none")
        top=z.argmax(-1)
        entry=dict(id=row["id"],split=row["split"],prompt_length=len(p),tokens=len(y),loss=ce.mean().item(),
                   eos_ce=ce[-1].item(),top_eos=int(top[-1]),match=(top==target).sum().item(),position_ce=ce.tolist())
        append(out/"loss.jsonl",entry)
        del z,ce
        if (j+1)%20==0 or j==0:print("validation",j+1,len(items),round(time.time()-start,1),flush=True)
    assert fingerprint(net)==initial and all(p.grad is None for p in net.parameters())
    append(out/"receipt.json",dict(n=len(items),fingerprint=initial,pin=cfg["pin"],updates=0,seconds=time.time()-start,
            peak=torch.cuda.max_memory_allocated(),base=cfg["base"],frozen=True))

if __name__=="__main__":
    main()
