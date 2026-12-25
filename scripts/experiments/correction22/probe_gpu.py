"""The frozen bundle initializes net, tok, cfg, parent, params. No optimizer."""
import boot
from boot import net, tok, cfg, tr, warm, read, out, parent, start, params
from pathlib import Path
import time, hashlib, json
import torch

@torch.no_grad()
def teacher(t, seq):
    z=tr.frozen(net,t,seq)
    assert not z.requires_grad and len(z)==len(seq)
    return z

def along(x,seq):
    assert len(seq)==len(x)
    scores=x.float().log_softmax(-1)
    return scores.gather(-1,torch.tensor(seq,device=x.device)[:,None]).flatten().tolist()

def describe(z,a,b,p):
    logq=z.float().log_softmax(-1)
    q=logq.exp()
    g=torch.nn.functional.one_hot(torch.tensor(a,device=z.device),num_classes=len(p)).float()
    ce=p-g
    kd=p-q
    return dict(new=logq[a].item(),old=logq[b].item(),delta=(logq[a]-logq[b]).item(),
            top=z.topk(8).indices.tolist(),ce=ce.norm().item(),kl=kd.norm().item(),mix=((ce+kd)/2).norm().item(),
            template_agreement=(ce@kd).item(),dot_new=kd[a].item(),dot_old=kd[b].item(),
            l2sum=float(q.sum()))

@torch.no_grad()
def run():
    net.eval()
    torch.use_deterministic_algorithms(True)
    assert len(params)==392
    tasks=read("probe")
    assert len(tasks)==(4 if cfg["smoke"] else 128)
    saved={}
    for offset,x in enumerate(tasks):
        old=x["old"]
        prompts={k:tr.op.ids(tok,x[k]) for k in ("public","teacher","generic","feedback") if k in x}
        assert max(map(len,prompts.values()))+len(old)<32768
        # All 128 contribute a next-token measurement at the same fixed greeting boundary.
        pi=prompts["public"]
        assert tok.decode(old[:3])=="小同学，"
        public=tr.op.logits(net,pi,old)
        ordinary=teacher(prompts["teacher"],old)
        if offset==0:
            assert torch.equal(public,teacher(pi,old))
        la,lb=public[3].float().log_softmax(-1),ordinary[3].float().log_softmax(-1)
        item=dict(id=x["id"],i=x["i"],prompts=prompts,anchor_kl=(lb.exp()@(lb-la)).item(),positions=[])
        for e in x["eligible"]:
            k=e["k"]; a=e["a"][0]; b=e["b"][0]
            assert old[k:k+len(e["b"])]==e["b"] and b==old[k] and b!=a
            pre=old[:k]
            row=dict(k=k,a=a,b=b,name=e["name"],conditions={})
            for name,t in prompts.items():
                # No target token is passed to the model at the first decision.
                zs=tr.op.logits(net,t+pre,[a])[0] if name=="public" else teacher(t+pre,[a])[0]
                if name=="public":p=zs.float().softmax(-1)
                saved[f'{x["i"]}_{e["name"]}_{name}']=zs.detach().cpu().clone()
                c=describe(zs,a,b,p)
                c["index"]=len(t)+k-1
                if e["name"]=="action":
                    for branch in ("a","b"):
                        seq=e[branch]
                        zz=tr.op.logits(net,t+pre,seq) if name=="public" else teacher(t+pre,seq)
                        c[branch]=along(zz,seq)
                        c[branch+"_shape_delta"]=(zz[0].float()-zs.float()).abs().max().item()
                row["conditions"][name]=c
            item["positions"].append(row)
        tr.append(out/"probabilities.jsonl",item)
        if (offset+1)%8==0 or cfg["smoke"]:print(offset+1,len(saved),round(time.time()-start,2),flush=True)
    warm.audit(net,parent,initial=True)
    assert not any(p.grad is not None for p in net.parameters())
    from safetensors.torch import save_file
    save_file(saved,out/"decisions.safetensors")
    (out/"done.json").write_text(json.dumps(dict(n=len(tasks),teacher=warm.validate(parent),steps=0,
        gradients=0,elapsed=time.time()-start,dtype=str(public.dtype),vocab=public.size(-1),torch=torch.__version__,
        peak=torch.cuda.max_memory_allocated(),deterministic=True),allow_nan=False))
run()
