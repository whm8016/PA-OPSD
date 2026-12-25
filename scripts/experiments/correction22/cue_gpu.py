"""Read one prefix without either target, then force two anonymous, right-padded paths."""
import json, time
from safetensors.torch import save_file
from boot import torch, net, tok, cfg, warm, tr, parent, read, start, out


@torch.inference_mode()
def measure():
    torch.use_deterministic_algorithms(True)
    assert cfg["arm"]=="cue" and cfg["batch"]==1
    net.set_adapter("snapshot")
    net.eval()
    net.requires_grad_(False)
    assert net.active_adapter=="snapshot" and not any(t.requires_grad for t in net.parameters())
    data=read("inputs")
    assert len(data)==(4 if cfg["smoke"] else 128)
    n=0
    for j,x in enumerate(data):
        p=tr.op.ids(tok,x["active"])
        seq=x["path"]
        k=x["first"]
        first=tr.op.logits(net,p,seq)[k]
        assert not first.requires_grad and first.isfinite().all()
        r=dict(i=x["i"],id=x["id"],active=p,index=len(p)+k-1,token=seq[k],top=int(first.argmax()),
               lp=float(first.float().log_softmax(0)[seq[k]]),conditions={})
        del first
        if "messages" in x:
            file={}
            assert len(x["choices"])==2 and x["choices"][0][0]!=x["choices"][1][0]
            L=max(map(len,x["choices"]))
            for key,m in x["messages"].items():
                msg=tr.op.ids(tok,m)
                pre=msg+x["prefix"]
                assert len(pre)+L<32768
                # logits() uses response[:-1]. No candidate ID is present in this pass.
                g=tr.op.logits(net,pre,[tok.eos_token_id])[0]
                assert g.shape==(152064,) and g.isfinite().all() and not g.requires_grad
                file[key]=g.cpu().contiguous().clone()
                record=dict(msg=msg,index=len(pre)-1,top=int(g.argmax()),width=L,paths=[])
                for a,c in enumerate(x["choices"]):
                    assert c and tok.eos_token_id not in c
                    ids=c+[tok.eos_token_id]*(L-len(c))
                    z=tr.op.logits(net,pre,ids)
                    assert z.shape==(L,152064) and z.isfinite().all() and not z.requires_grad
                    name=key+str(a)
                    file[name]=z[:len(c)].cpu().contiguous().clone()
                    record["paths"].append(dict(key=name,tokens=c,start=len(pre)-1,stop=len(pre)+len(c)-1,
                                              eos_padding=L-len(c)))
                    del z
                assert torch.equal(file[key+"0"][0],file[key+"1"][0])
                r["conditions"][key]=record
            save_file(file,out/(str(x["i"])+".safetensors"))
            n+=1
            del file
        tr.append(out/"scores.jsonl",r)
        if (j+1)%16==0 or cfg["smoke"]:
            print("cue",j+1,n,round(time.time()-start,1),flush=True)
    net.set_adapter("default")
    warm.audit(net,parent,initial=True)
    net.requires_grad_(False)
    assert not any(t.grad is not None or t.requires_grad for t in net.parameters())
    (out/"done.json").write_text(json.dumps(dict(teacher=warm.validate(parent),n=len(data),pairs=n,
        steps=0,gradients=0,deterministic=True,seconds=time.time()-start,seed=42,peak=torch.cuda.max_memory_allocated()),
        allow_nan=False),encoding="utf8")


if __name__=="__main__":
    measure()
