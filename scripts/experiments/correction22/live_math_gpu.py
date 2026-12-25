"""Forward-only replay on genuine training prefixes. No target labels or comparison words read here."""
import json,time
from boot import net,tok,cfg,tr,warm,out,parent,read,start
from revisit_gpu import load_adapters,verify_weights
import torch
from safetensors.torch import save_file

@torch.inference_mode()
def evaluate():
    torch.use_deterministic_algorithms(True)
    net.eval()
    tasks=read("inputs")
    assert len(tasks)==(4 if cfg["smoke"] else 128)
    models=load_adapters()
    models["teacher"]=("snapshot",parent)
    saved={}
    for arm,(name,path) in models.items():
        net.set_adapter(name)
        net.eval();net.requires_grad_(False)
        assert net.active_adapter==name and not any(p.requires_grad for p in net.parameters())
        verify_weights(name,path)
        for pos,x in enumerate(tasks):
            i=x["i"]
            fields=["public"]
            if arm=="teacher":fields=["active","teacher"]+(["generic","feedback"] if x["cuts"] else [])
            msg={k:tr.op.ids(tok,x[k]) for k in fields}
            assert not x["cuts"] or set(x["cuts"])=={"splice","local"}
            seq=x["path"]
            n=x["first"]
            if arm=="teacher":
                # Length and prefix identical to the training pass at the fixed snapshot.
                scores=tr.op.logits(net,msg["active"],seq)
                root=scores[n]
                a="active"
            else:
                root=tr.op.logits(net,msg["public"]+seq[:n],[tok.eos_token_id])[0]
                a="public"
            assert root.shape==(152064,) and not root.requires_grad and root.isfinite().all()
            record=dict(i=i,id=x["id"],prompts=msg,first=len(msg[a])+n-1,top=int(root.argmax()),
                        first_lp=float(root.float().log_softmax(0)[seq[n]]),positions={})
            for kind,pre in x["cuts"].items():
                for condition in fields:
                    p=msg[condition]
                    if condition=="active":
                        if len(pre)<n or len(pre)>=len(seq) or seq[:len(pre)]!=pre:continue
                        g=scores[len(pre)]
                    else:
                        assert len(p)+len(pre)<32768
                        g=tr.op.logits(net,p+pre,[tok.eos_token_id])[0]
                    assert g.shape==(152064,) and g.isfinite().all() and not g.requires_grad
                    key=f"{arm}_{condition}_{kind}_{i}"
                    saved[key]=g.detach().cpu().contiguous().clone()
                    record["positions"][key]=dict(index=len(p)+len(pre)-1,top=int(g.argmax()))
            tr.append(out/(arm+".jsonl"),record)
            if arm=="teacher":del scores
            if (pos+1)%16==0 or cfg["smoke"]:print(arm,pos+1,len(saved),round(time.time()-start,2),flush=True)
        verify_weights(name,path)
    # PEFT restores default LoRA flags on selection. Audit that layout before the final freeze.
    net.set_adapter("default")
    warm.audit(net,parent,initial=True)
    net.requires_grad_(False)
    assert not any(p.grad is not None or p.requires_grad for p in net.parameters())
    save_file(saved,out/"positions.safetensors")
    (out/"done.json").write_text(json.dumps(dict(n=len(tasks),steps=0,gradients=0,teacher=warm.validate(parent),
        models=cfg["models"],seconds=time.time()-start,torch=torch.__version__,peak=torch.cuda.max_memory_allocated(),
        records=len(saved),seed=42,deterministic=True),allow_nan=False))
if __name__=="__main__":
    evaluate()
