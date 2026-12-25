"""Only public prefixes and immutable adapters. No optimizer, teacher prompt or critique on this device."""
import boot
from boot import net,tok,cfg,tr,warm,out,params,parent,read,start
import hashlib,time,json,re
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file

def verify_weights(name,d):
    ref=load_file(str(d/"adapter_model.safetensors"))
    assert len(ref)==392
    for n,p in net.named_parameters():
        if ".lora_" in n and "."+name+"." in n:
            key=n.replace("."+name+".",".")
            assert torch.equal(ref.pop(key),p.detach().cpu()),key
    assert not ref

def load_adapters():
    assert set(cfg["models"])=={"mix","ce","kl"}
    adapters={"base":("default",parent)}
    for key,src in cfg["models"].items():
        assert key in ("mix","ce","kl") and re.fullmatch(key+r"_(smoke|fit)[0-9]+",src["folder"])
        d=Path.cwd().parent/src["folder"]/"result/adapter"
        for name,expected in src["files"].items():
            assert hashlib.sha256((d/name).read_bytes()).hexdigest()==expected
        name="read"+key
        net.load_adapter(str(d),adapter_name=name,is_trainable=False)
        adapters[key]=(name,d)
    return adapters

@torch.inference_mode()
def score():
    torch.use_deterministic_algorithms(True)
    net.eval()
    tasks=read("inputs")
    assert len(tasks)==(4 if cfg["smoke"] else 128)
    adapters=load_adapters()
    saved={}; anchors={}
    for key,(adapter,d) in adapters.items():
        net.set_adapter(adapter);net.eval()
        net.requires_grad_(False)
        assert not any(v.requires_grad for v in net.parameters()) and net.active_adapter==adapter
        verify_weights(adapter,d)
        for idx,x in enumerate(tasks):
            p=tr.op.ids(tok,x["public"])
            def logit(pre):
                # tr.op.logits sends only p+pre to the model. The dummy response is discarded by [:-1].
                q=tr.op.logits(net,p+pre,[tok.eos_token_id])[0].cpu()
                assert q.shape==(152064,) and torch.isfinite(q).all() and not q.requires_grad
                return q
            root=logit(x["anchor"])
            if key=="base":anchors[idx]=root
            first=anchors[idx].float().log_softmax(0)
            here=root.float().log_softmax(0)
            base_kl=float(first.exp()@(first-here))
            positions=[]
            for v in x["cuts"]:
                a,b=v["a"],v["b"]
                z=logit(v["pre"])
                name=f'{key}_{x["i"]}_{v["num"]}'
                saved[name]=z.contiguous().clone()
                positions.append(dict(index=len(p)+len(v["pre"])-1,name=name,new=float(z[a]),old=float(z[b]),
                             margin=float(z[a])-float(z[b]),top=int(z.argmax())))
            tr.append(out/(key+".jsonl"),dict(i=x["i"],id=x["id"],prompt=p,anchor_top=int(root.argmax()),
                  base_kl=base_kl,positions=positions))
            if (idx+1)%16==0 or cfg["smoke"]: print(key,idx+1,len(saved),round(time.time()-start,1),flush=True)
        verify_weights(adapter,d)
    net.set_adapter("default")
    warm.audit(net,parent,initial=True)
    assert not any(p.grad is not None for p in net.parameters())
    save_file(saved,out/"positions.safetensors")
    (out/"done.json").write_text(json.dumps(dict(steps=0,n=len(tasks),teacher=warm.validate(parent),
          models=cfg["models"],records=len(saved),seconds=time.time()-start,torch=torch.__version__,
          seed=42,gradients=0,deterministic=True,peak=torch.cuda.max_memory_allocated()),allow_nan=False))
if __name__=="__main__":
    score()
