"""Measure the pinned fallback demonstrations. Never feeds a privileged input to a trained student."""
import json,time
from boot import net,tok,cfg,tr,warm,out,parent,read,start
from revisit_gpu import load_adapters,verify_weights
import torch
from safetensors.torch import save_file

@torch.inference_mode()
def run():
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
            p=tr.op.ids(tok,x["teacher" if arm=="teacher" else "public"])
            y=tok(x["text"],add_special_tokens=False).input_ids+[tok.eos_token_id]
            assert len(p)+len(y)<32768 and y==x["seq"]
            z=tr.op.logits(net,p,y)
            assert z.shape==(len(y),152064) and not z.requires_grad
            vals=z.float().log_softmax(-1).gather(1,torch.tensor(y,device=z.device)[:,None]).flatten()
            assert vals.isfinite().all()
            record=dict(i=x["i"],id=x["id"],prompt=p,sequence=y,first=len(p)-1,last=len(p)+len(y)-2,
                        scores=vals.tolist(),spot=None)
            if x["k"] is not None:
                k=x["k"]
                assert 0<=k<len(y)-1
                # Only the original prefix is visible. No alternative is sent to this worker.
                cut=tr.op.logits(net,p+y[:k],[tok.eos_token_id])[0]
                key=f'{arm}_{x["i"]}'
                for label,t in [(key,cut),(key+"_full",z[k])]:
                    saved[label]=t.detach().cpu().contiguous().clone()
                record["spot"]=dict(index=len(p)+k-1,k=k,key=key,old=y[k],
                   max_diff=(z[k].float()-cut.float()).abs().max().item())
                del cut,t
            tr.append(out/(arm+".jsonl"),record)
            del z,vals
            if (pos+1)%16==0 or cfg["smoke"]:print(arm,pos+1,len(saved),round(time.time()-start,2),flush=True)
        verify_weights(name,path)
    net.set_adapter("default")
    warm.audit(net,parent,initial=True)
    assert not any(p.grad is not None for p in net.parameters())
    save_file(saved,out/"positions.safetensors")
    (out/"done.json").write_text(json.dumps(dict(n=len(tasks),steps=0,gradients=0,teacher=warm.validate(parent),
          models=cfg["models"],seconds=time.time()-start,torch=torch.__version__,peak=torch.cuda.max_memory_allocated(),
          records=len(saved),seed=42,deterministic=True),allow_nan=False))
if __name__=="__main__":
    run()
