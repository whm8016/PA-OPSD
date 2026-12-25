"""Single round of QLoRA reply-only teacher forcing. No dev targets or teacher weights."""
import time,json,sys,hashlib,math
from pathlib import Path
import torch
from safetensors.torch import load_file
from peft import set_peft_model_state_dict
from evaluate import init,sha,pair,append,fingerprint,op,data

@torch.no_grad()
def gradients(z,target,n):
    g=z.grad.float()
    assert torch.isfinite(g).all()
    expected=[]
    errs=[]
    for i in range(0,len(z),24):
        q=z[i:i+24].float().softmax(-1)
        q[torch.arange(len(q),device=q.device),target[i:i+24]]-=1
        q/=n*len(z)
        expected.append(q.norm())
        errs.append((q-g[i:i+24]).norm())
    rel=(torch.stack(errs).norm()/torch.stack(expected).norm()).item()
    per=g.norm(dim=-1)
    assert rel<0.012 and per.max()>0 and per[-1]>0
    return per.tolist(),rel

@torch.no_grad()
def base_probe(net,p,y):
    net.eval()
    with net.disable_adapter():
        return op.logits(net,p,y).cpu()

def update(net,tok,batch,params,opt,out,step,smoke):
    assert len(batch)==4
    torch.manual_seed(42+4*(step-1))
    opt.zero_grad(set_to_none=True)
    total=0
    ce=0.
    actual=[]
    for j,row in enumerate(batch):
        assert row["split"]=="train" and set(row)=={"id","prompt","target","content","public","prediction","split"}
        p,y=pair(tok,row)
        if not j:
            frozen=base_probe(net,p,y)
            anchor=(p,y)
        net.train()
        z=op.logits(net,p,y)
        assert len(z)==len(y) and z.requires_grad
        z.retain_grad()
        target=torch.tensor(y,device=z.device)
        if step==1:
            # Check that row zero is conditioned only on the prompt. Length-dependent
            # attention paths can differ slightly, so compare distributions across rows.
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                full=net(input_ids=torch.tensor([p+y],device=z.device),use_cache=False,
                         logits_to_keep=len(y)+1).logits[0].float()
                a=full[:-1].softmax(-1)
                b=z.detach().float().softmax(-1)
                exact=(a-b).abs().sum(-1).mean().item()/2
                off=(full[1:].softmax(-1)-b).abs().sum(-1).mean().item()/2
                assert exact<0.05 and off>exact+0.2
                append(out/"shift.jsonl",dict(id=row["id"],start=len(p)-1,n=len(y),correct_tv=exact,off_by_one_tv=off))
                del full,a,b
        each=torch.nn.functional.cross_entropy(z.float(),target,reduction="none")
        loss=each.mean()
        (loss/4).backward()
        g,rel=gradients(z,target,4)
        if not j:
            before=z.detach().cpu()
        actual.append(row["id"])
        append(out/"rollouts.jsonl",dict(id=row["id"],step=step,prompt=p,tokens=y,loss=loss.item(),
               position_ce=each.detach().tolist(),grad=g,direct_error=rel,offset=len(p)-1,eos=y[-1]))
        total+=len(y)
        ce+=loss.item()/4
        del z,loss,each,target
    assert all(p.grad is not None for p in params)
    assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
    grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
    assert grad>0 and opt.param_groups[0]["lr"]==5e-5
    ref=[p.detach().clone() for p in params]
    opt.step()
    assert all(opt.state[p]["step"].item()==step for p in params)
    with torch.no_grad():
        change=sum((p-v).float().square().sum().item() for p,v in zip(params,ref,strict=True))**.5
        assert 0<change<math.inf and torch.equal(frozen,base_probe(net,*anchor))
        net.train()
        delta=(before.float()-op.logits(net,*anchor).cpu().float()).norm().item()
        assert 0<delta<math.inf
    append(out/"steps.jsonl",dict(step=step,ids=actual,lr=opt.param_groups[0]["lr"],grad=grad,
           loss=ce,lora_delta=change,logits_delta=delta,base_unchanged=True,tokens=total,seed=42+4*(step-1)))
    if step==1 or step%5==0:
        print("step",step,ce,grad,change,flush=True)

@torch.no_grad()
def check_reload(net,tok,out,train):
    net.eval()
    net.save_pretrained(out/"adapter",selected_adapters=["default"])
    p,y=pair(tok,train[0])
    live=op.logits(net,p,y).cpu()
    fp=fingerprint(net)
    last=[p for p in net.parameters() if p.requires_grad][-1]
    last.zero_()
    assert fingerprint(net)!=fp
    set_peft_model_state_dict(net,load_file(str(out/"adapter/adapter_model.safetensors")),adapter_name="default")
    assert fingerprint(net)==fp and torch.equal(live,op.logits(net,p,y).cpu())

@torch.inference_mode()
def generate(net,tok,out,dev):
    net.eval()
    for j,t in enumerate(dev):
        assert set(t)=={"id","prediction","public","prompt"}
        p=op.ids(tok,t["public"])
        assert p==t["prompt"] and len(p)+384<=32768
        x=torch.tensor([p],device="cuda",dtype=torch.long)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            seq=net.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=384,do_sample=False,
                             pad_token_id=tok.eos_token_id,use_cache=True)
        assert torch.equal(seq[:,:len(p)],x)
        s=seq[0,len(p):].tolist()
        stops={151643,151645}
        assert not stops.intersection(s[:-1]) and (s[-1] in stops or len(s)==384)
        append(out/"responses.jsonl",dict(id=t["id"],prediction=t["prediction"],prompt=p,tokens=s,
               content=tok.decode(s,skip_special_tokens=True),stopped=s[-1] in stops))
        if j==0 or (j+1)%5==0:
            print("dev",j+1,len(dev),len(s),flush=True)

def main():
    base,old,adapter=map(Path,sys.argv[1:])
    c=json.loads(Path("config.json").read_text())
    assert c["operation"]=="train" and sha(Path("train.py"))==c["entry"]
    for name,h in c["files"].items():
        assert sha(Path(name))==h
    tr,dv=[data.read_jsonl(Path(k+".jsonl")) for k in ("train","dev")]
    smoke=c["smoke"]
    assert (len(tr),len(dv))==((4,4) if smoke else ((420,140) if c["variant"]=="V4" else (128,140)))
    assert len({x["id"] for x in tr+dv})==len(tr)+len(dv)
    assert not Path("check.jsonl").exists()
    out=Path("result")
    out.mkdir()
    start=time.time()
    torch.use_deterministic_algorithms(True)
    net,tok=init(c,base,old,adapter,True)
    params=[p for p in net.parameters() if p.requires_grad]
    assert len(params)==392 and sum(p.numel() for p in params)==20185088
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0.)
    initial=fingerprint(net)
    print("loaded",initial,len(tr),flush=True)
    for i in range(0,len(tr),4):
        update(net,tok,tr[i:i+4],params,opt,out,i//4+1,smoke)
        if i==0:
            first=fingerprint(net)
            if not smoke:
                assert c["first"]==first
    final=fingerprint(net)
    assert initial!=final
    check_reload(net,tok,out,tr)
    saved=sha(out/"adapter/adapter_model.safetensors")
    assert saved!=c["pin"]
    append(out/"training.json",dict(pin=c["pin"],init=initial,first=first,final=final,saved=saved,
           updates=len(tr)//4,reload=True,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()))
    print("trained",saved,flush=True)
    opt.zero_grad(set_to_none=True)
    net.requires_grad_(False)
    generate(net,tok,out,dv)
    assert fingerprint(net)==final and all(p.grad is None for p in net.parameters())
    append(out/"receipt.json",dict(responses=len(dv),saved=saved,final=final,elapsed=time.time()-start))

if __name__=="__main__":
    main()
