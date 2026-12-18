"""Two matched generations, only default LoRA is ever optimised. No API or hidden test labels."""
from pathlib import Path
import json,time,math,shutil
import torch
from safetensors.torch import load_file,save_file
import lib
from gpu_shared import execute,append,check_model,initialize,parameters,signature,save,read,digest,load
from deploy import generate,assign

def check_grad(z,target,scale,kt=False):
    # Compare the actual gradient at logits with the derivative of the stated loss.
    assert z.grad is not None and not z.grad.requires_grad
    obs=z.grad.float()
    with torch.no_grad():
        d=z.detach().float().softmax(-1)
        if kt:
            d-=target.float().softmax(-1)
            w=torch.ones(len(z),device=z.device)
            w[:8]=3
            d*=w[:,None]/w.sum()
        else:
            d[torch.arange(len(z),device=z.device),target]-=1
            d/=len(z)
        d*=scale
        err=(d-obs).norm()/d.norm().clamp_min(1e-10)
        norms=obs.norm(dim=-1)
        assert err.item()<.012 and torch.isfinite(norms).all() and norms.max().item()>0
        return dict(gradient=norms.tolist(),relative_error=err.item(),positive=int((norms>0).sum()))

def teach(net,prefix,tokens):
    net.eval()
    original=lib.reference(net,prefix,tokens)
    assert not original.requires_grad and not net.training and net.active_adapter=="default"
    assert all(not p.requires_grad and p.grad is None for p in parameters(net,"snapshot").values())
    assert all(p.requires_grad for p in parameters(net,"default").values())
    return original

def draw(net,tok,ps,limit,seed,fixed):
    torch.manual_seed(seed)
    try:
        if fixed:
            net.set_adapter("snapshot")
            net.requires_grad_(False)
        assert net.active_adapter==("snapshot" if fixed else "default")
        return lib.sample(net,tok,ps,limit,False)
    finally:
        if fixed:net.set_adapter("default")

def delta(net,start):
    with torch.no_grad():
        changes={}
        effective=[]
        for n,p in parameters(net,"default").items():
            changes[n]=(p.detach()-start[n]).float().norm().item()
            if ".lora_A." in n:
                key=n.replace(".lora_A.",".lora_B.")
                q=net.get_parameter(key)
                effective.append(lib.change(p,q,start[n],start[key],2))
        assert len(changes)==392 and len(effective)==196 and sum(effective)>0
        return dict(updated=sum(v>0 for v in changes.values()),l2=math.sqrt(sum(t*t for t in changes.values())),
          active_products=sum(t>0 for t in effective),effective_l2=math.sqrt(sum(t*t for t in effective)),
          tensors=changes,products=effective)

def save_model(net,root,tag,adapter):
    path=root/tag
    path.mkdir()
    shutil.copyfile(adapter/"adapter_config.json",path/"adapter_config.json")
    state={k.replace(".default.","."):v.detach().cpu().contiguous() for k,v in parameters(net,"default").items()}
    assert len(state)==392
    save_file(state,str(path/"adapter_model.safetensors"),metadata={"format":"pt"})
    actual=load_file(str(path/"adapter_model.safetensors"))
    assert state.keys()==actual.keys() and all(torch.equal(v,actual[k]) for k,v in state.items())
    return {k.name:digest(k) for k in sorted(path.iterdir())}

def train_step(net,tok,out,key,arm,step,items,seed,meta,static,optimizer,params,cfg,notes):
    optimizer.zero_grad(set_to_none=True)
    assert net.active_adapter=="default" and all(p.grad is None for p in net.parameters())
    before=signature(net)
    fixed=arm=="fixed"
    a=1. if arm=="ce" else meta["ce"]
    scale=1/len(items)
    prompts=[r["prompt"] for r in items]
    samples=draw(net,tok,prompts,meta["cap"],seed,fixed) if a<1 else [None]*len(items)
    assert check_model(net,meta["snapshot"],static,True)==meta["snapshot"]
    anchor=None
    loss=0
    for r,y in zip(items,samples,strict=True):
        p=r["prompt"]
        t=r["teacher_ids"]
        if arm in ("updated","sham"):
            msg=[dict(x) for x in r["teacher"]]
            msg[-1]["content"]+="\n"+notes[arm][str(r["i"])]
            t=tok.apply_chat_template(msg,tokenize=True,add_generation_prompt=True)
        g=r["target"]
        assert max(len(t)+meta["cap"],len(p)+len(g))<=net.config.max_position_embeddings
        net.train()
        z=lib.logits(net,p,g)
        assert z.requires_grad and z.shape==(len(g),net.config.vocab_size)
        z.retain_grad()
        target=torch.tensor(g,device=z.device)
        ce=torch.nn.functional.cross_entropy(z.float(),target)
        (ce*(a*scale)).backward()
        rec=dict(key=key,step=step,i=r["i"],arm=arm,seed=seed,prompt=p,target=g,ce=ce.item(),a=a,
             ce_grad=check_grad(z,target,a*scale),tokens=y,kl=0.,kl_grad=None,teacher=None,student=before,
             teacher_frozen=meta["snapshot"],generator=None)
        del z,ce
        if a<1:
            assert y and len(y)<=meta["cap"] and not set(y[:-1]).intersection(cfg["stops"])
            ref=teach(net,t,y)
            net.train()
            z=lib.logits(net,p,y)
            assert z.requires_grad and ref.shape==z.shape==(len(y),net.config.vocab_size)
            z.retain_grad()
            kl=lib.loss_fn(z,ref,"forward")
            (kl*((1-a)*scale)).backward()
            rec.update(teacher=t,kl=kl.item(),kl_grad=check_grad(z,ref,(1-a)*scale,True),
               generator=meta["snapshot"] if fixed else before,ended=y[-1] in cfg["stops"],
               content=tok.decode(y,skip_special_tokens=True))
            if anchor is None:
                anchor=(p,t,y,z.detach().cpu(),ref.cpu())
            del z,kl,ref
        rec["loss"]=a*rec["ce"]+(1-a)*rec["kl"]
        loss+=rec["loss"]*scale
        append(out/"rollouts.jsonl",rec)
    assert all(p.grad is not None for p in params) and math.isfinite(loss)
    active=int((torch.stack([p.grad.norm() for p in params])>0).sum())
    norm=torch.nn.utils.clip_grad_norm_(params,meta["clip"],error_if_nonfinite=True).item()
    assert active>0 and norm>0 and optimizer.param_groups[0]["lr"]==meta["lr"]
    optimizer.step()
    assert all(int(optimizer.state[p]["step"].item())==step for p in params)
    after=signature(net)
    assert before!=after
    max_delta=None
    if anchor:
        p,t,y,u,v=anchor
        ref=teach(net,t,y)
        assert torch.equal(ref.cpu(),v)
        with torch.no_grad():
            now=lib.logits(net,p,y).cpu()
            max_delta=(now.float()-u.float()).abs().max().item()
            assert math.isfinite(max_delta) and max_delta>0
        del ref,u,v,anchor
    frozen=check_model(net,meta["snapshot"],static,True)
    append(out/"steps.jsonl",dict(key=key,step=step,seed=seed,loss=loss,lr=meta["lr"],before=before,after=after,
         active=active,teacher=frozen,grad_norm=norm,max_student_logit_change=max_delta,
         max_teacher_logit_change=0 if a<1 else None,peak=torch.cuda.max_memory_allocated()))
    print(key,step,round(loss,4),round(norm,5),max_delta,torch.cuda.max_memory_allocated(),flush=True)
    optimizer.zero_grad(set_to_none=True)

def run(out,base,adapter):
    # Fail closed if an operation has no deterministic implementation on this host.
    import os
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    net,tok,meta,cfg,static=initialize(out,base,adapter,True)
    assert torch.are_deterministic_algorithms_enabled()
    save(out/"repro.json",dict(strict=True,cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],benchmark=False))
    tasks=[json.loads(l) for l in read("training.jsonl").splitlines()]
    roster={x["i"]:x for x in tasks}
    assert list(roster)==meta["selected"] and cfg["trainable"]>0 and tok.eos_token_id==151645
    for r in tasks:
        assert tok.apply_chat_template(r["public"],tokenize=True,add_generation_prompt=True)==r["prompt"]
        assert tok.apply_chat_template(r["teacher"],tokenize=True,add_generation_prompt=True)==r["teacher_ids"]
        assert tok.encode(r["example"],add_special_tokens=False)+[tok.eos_token_id]==r["target"]
    notes=load("notes.json") if meta["feedback"] else {}
    params=list(parameters(net,"default").values())
    assert len(params)==392
    snap=parameters(net,"snapshot")
    start_time=time.time()
    endpoints={}
    total=0
    for seed,schedule in meta["orders"].items():
        for arm in meta["variants"]:
            tag=arm+"_"+seed
            if meta["parents"]:
                parent=meta["parents"][("live" if arm in ("sham","updated") else arm)+"_"+seed]
                assign(net,parent)
                parent_sha=parent["weights"]
            else:
                with torch.no_grad():
                    for n,p in parameters(net,"default").items():
                        p.copy_(snap[n.replace(".default.",".snapshot.")])
                parent_sha=meta["snapshot"]
            assert signature(net)==parent_sha
            check_model(net,meta["snapshot"],static,True)
            initial={n:p.detach().clone() for n,p in parameters(net,"default").items()}
            opt=torch.optim.AdamW(params,lr=meta["lr"],weight_decay=meta["wd"])
            if meta["stage"]=="short":
                subset=[roster[i] for i in schedule[0]["ids"]]
                generate(net,tok,subset,cfg,"before",out/"training_read.jsonl")
            for j,row in enumerate(schedule,1):
                assert len(row["ids"])==meta["batch"]
                train_step(net,tok,out,tag,arm,j,[roster[i] for i in row["ids"]],row["seed"],
                             meta,static,opt,params,cfg,notes)
                total+=1
            measure=delta(net,initial)
            save(out/(tag+".json"),measure)
            del opt,initial
            if meta["stage"]=="short":
                generate(net,tok,subset,cfg,"after",out/"training_read.jsonl")
                # Independent single-step replay from the same snapshot, never used for G1.
                real=signature(net)
                with torch.no_grad():
                    for n,v in parameters(net,"default").items():
                        v.copy_(snap[n.replace(".default.",".snapshot.")])
                assert signature(net)==meta["snapshot"]
                rec=out/"replay"
                rec.mkdir()
                opt2=torch.optim.AdamW(params,lr=meta["lr"],weight_decay=meta["wd"])
                train_step(net,tok,rec,"fixed_replay","fixed",1,subset,schedule[0]["seed"],meta,static,opt2,params,cfg,{})
                del opt2
                save(rec/"compare.json",dict(live=real,fixed=signature(net),steps=1))
                assert signature(net)==real, "first update must agree bitwise"
            elif meta["stage"]=="g1" and arm=="live":
                generate(net,tok,tasks,cfg,tag,out/"training_read.jsonl")
            endpoints[tag]=dict(key=tag,weights=signature(net),parent=parent_sha,steps=len(schedule),
                   files=save_model(net,out,tag,adapter),l2=measure["l2"],effective_l2=measure["effective_l2"])
            print("saved",tag,endpoints[tag]["weights"],measure["updated"],measure["l2"],flush=True)
            torch.cuda.empty_cache()
    frozen=check_model(net,meta["snapshot"],static,True)
    save(out/"done.json",dict(api=0,steps=total,fixed=frozen,peak=torch.cuda.max_memory_allocated(),
             elapsed=time.time()-start_time,checkpoints=endpoints))

if __name__=="__main__":
    execute(run)
