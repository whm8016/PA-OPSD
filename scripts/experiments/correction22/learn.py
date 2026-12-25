"""Remote student. Only local signed-off reasons enter teacher prompts. Never uses a network client."""
import os,sys,time,json,hashlib,math
from pathlib import Path
import torch
from scripts.experiments.study_cards.plan_a import train as tr,warm
from scripts.experiments.study_cards.plan_a.train import op,bridge,append
from loss import objective,inspect_gradient

def fingerprint(params):
    h=hashlib.sha256()
    for p in params:
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(",",":"),sort_keys=True,allow_nan=False).encode()).hexdigest()

def exchange(out,number,rows,prompts,ss,cfg,student):
    queries=[dict(i=x["i"],id=x["id"],prompt=p,tokens=s,binding=digest([x["id"],p,s]))
             for x,p,s in zip(rows,prompts,ss,strict=True)]
    data=dict(stage=cfg["key"],step=number,seed=42+4*(number-1),bind=digest(cfg),student=student,queries=queries)
    key=digest(data)
    stem=out/"wire"/f"{number:02d}"
    stem.with_suffix(".part").write_text(json.dumps(data,ensure_ascii=False),encoding="utf8")
    stem.with_suffix(".part").replace(stem.with_suffix(".ask"))
    print("review",number,key,flush=True)
    until=time.monotonic()+1800
    while not stem.with_suffix(".reply").exists():
        assert time.monotonic()<until,"review timeout"
        time.sleep(.5)
    payload=json.loads(stem.with_suffix(".reply").read_text("utf8"))
    assert payload["request"]==key and payload["sha"]==digest(payload["answers"]) and len(payload["answers"])==4
    for d,x,p,s in zip(payload["answers"],rows,prompts,ss,strict=True):
        assert d["binding"]==digest([x["id"],p,s])
        assert d["accepted"]==(d["edit"] is not None)
    return payload["answers"]

def checks(net,params,opt):
    assert net.active_adapter=="default"
    names={id(p) for n,p in net.named_parameters() if ".default." in n and ".lora_" in n}
    assert names=={id(q) for q in params}=={id(q) for q in net.parameters() if q.requires_grad}
    assert len(opt.param_groups)==1 and list(map(id,opt.param_groups[0]["params"]))==list(map(id,params))
    assert opt.param_groups[0]["lr"]==5e-5 and opt.param_groups[0]["weight_decay"]==0
    assert all(p.grad is None for n,p in net.named_parameters() if id(p) not in names)

def prepare(x,p,s,d,tok):
    e=d["edit"]
    if e:
        k=e["k"];gold=e["gold"]
        assert 0<=k<min(len(s),len(gold)) and s[:k]==gold[:k] and s[k]!=gold[k]
        assert s[k]==e["b"] and gold[k]==e["a"] and tok.eos_token_id not in gold
        assert tok.decode(gold,skip_special_tokens=False)==e["text"]
        assert "<|" not in e["why"] and len(e["why"])<=110
        chat=[dict(y) for y in x["teacher"]]
        chat[-1]["content"]+=x["note"]+e["why"]
        path=s[:k+1]
        assert path[:-1]==gold[:k]
    else:
        k=0;gold=tok(x["content"],add_special_tokens=False).input_ids+[tok.eos_token_id]
        chat=x["teacher"];path=s
    teacher=op.ids(tok,chat)
    assert teacher==d["teacher"] and teacher!=p
    assert len(teacher)+len(path)<=32768 and len(p)+max(len(gold),len(path))<=32768
    return k,gold,teacher,path

def direct(net,p,seq,k,w,kind,tgt=None,t=None):
    net.train()
    z=op.logits(net,p,seq)
    assert z.requires_grad and len(z)==len(seq)
    z.retain_grad()
    raw,weighted=objective(z,k,w,kind,tgt,t)
    weighted.backward()
    summary=inspect_gradient(z,k,w,kind,tgt,t)
    summary.update(raw=raw.item(),loss=weighted.item(),first_index=len(p)+k-1)
    return summary,z[k].detach().float().cpu()

def dot(a,b):
    return torch.stack([torch.dot(x.flatten(),y.flatten()) for x,y in zip(a,b,strict=True)]).sum().item()

def step(net,tok,rows,params,opt,out,cfg,num):
    assert len(rows)==4
    a,b=cfg["weights"]
    assert (a,b)=={"ce":(1.,0.),"kl":(0.,1.),"mix":(.5,.5)}[cfg["key"]]
    checks(net,params,opt);opt.zero_grad(set_to_none=True)
    ps=[op.ids(tok,x["public"]) for x in rows]
    torch.manual_seed(42+4*(num-1))
    before=[p.detach().clone() for p in params]
    start=fingerprint(params)
    ss=bridge.sample(net,tok,ps,192,False)
    decisions=exchange(out,num,rows,ps,ss,cfg,start)
    controls=sum(int(x["accepted"]) for x in decisions)
    if cfg["smoke"]:assert 0<controls<4,"missing smoke branch"
    phase=None
    groups={k:[torch.zeros_like(p,dtype=torch.float32) for p in params] for k in ("ce","kl")}
    def record(i,g):
        groups[phase][i].add_(g.detach())
    hooks=[p.register_hook(lambda g,i=i:record(i,g)) for i,p in enumerate(params)]
    losses=[]
    for i,(x,p,s,d) in enumerate(zip(rows,ps,ss,decisions,strict=True)):
        k,gold,t,path=prepare(x,p,s,d,tok)
        old=d["edit"]
        result=dict(id=x["id"],i=x["i"],prompt=p,tokens=s,gold=gold,teacher=t,kl_path=path,
            binding=d["binding"],review=d["review"],k=k,accepted=d["accepted"],step=num,
            template="corrected" if old else "fallback",seed=42+4*(num-1),
            ce=None,kl=None,teacher_index=len(t)+k-1,student_index=len(p)+k-1)
        # Detached scoring for all arms, including the pure CE arm, permits matched diagnostics.
        ref=tr.frozen(net,t,path)[k:].detach().clone()
        assert not ref.requires_grad and ref.grad_fn is None
        if old:
            assert len(ref)==1
            plain=tr.frozen(net,op.ids(tok,x["teacher"]),path)[k].float()
            def contrast(y):
                z=y.float().log_softmax(-1)
                return [z[gold[k]].item(),z[s[k]].item()]
            result["teacher_feedback"]=contrast(ref[0])
            result["teacher_plain"]=contrast(plain)
            del plain
        if i==0:
            with torch.no_grad():
                anchor=(t,p,path,k,ref.cpu(),op.logits(net,p,path)[k:].detach().cpu().clone())
        if a:
            phase="ce"
            result["ce"],cez=direct(net,p,gold,k,a,"ce",tgt=gold)
        if b:
            phase="kl"
            result["kl"],klz=direct(net,p,path,k,b,"kl",t=ref)
        if old:
            z=klz if b else cez
            result["student"]=contrast(z)
            if a and b:result["same_prefix_bf16_max_diff"]=(klz-cez).abs().max().item()
            result["ce_kl_logit_dot"]=None
            prob=z.float().softmax(0)
            ce=prob.clone()
            ce[gold[k]]-=1
            kd=prob-ref[0].float().cpu().softmax(0)
            result["ce_kl_logit_dot"]=(ce@kd).item()
            result["feedback_logit_direction"]=(kd[s[k]]-kd[gold[k]]).item()
        result["loss"]=sum(result[key]["loss"] for key in ("ce","kl") if result[key])
        losses.append(result["loss"])
        append(out/"rollouts.jsonl",result)
        del ref
    for h in hooks:h.remove()
    checks(net,params,opt)
    u,v=groups["ce"],groups["kl"]
    cn=math.sqrt(dot(u,u));kn=math.sqrt(dot(v,v));cross=dot(u,v)
    assert (cn>0)==bool(a) and (kn>0)==bool(b)
    cosine=cross/(cn*kn) if cn and kn else None
    theoretical=math.sqrt(max(0.,cn*cn+kn*kn+2*cross))
    grad=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True).item()
    assert grad>0 and math.isclose(grad,theoretical,rel_tol=2e-5,abs_tol=1e-7)
    opt.step()
    finish=fingerprint(params)
    assert finish!=start and all(int(opt.state[q]["step"].item())==num for q in params)
    with torch.no_grad():
        diff=torch.stack([(q-r).float().square().sum() for q,r in zip(params,before,strict=True)])
        change=diff.sum().sqrt().item()
        assert 0<change<float("inf")
        t,p,path,k,oldref,oldz=anchor
        assert torch.equal(oldref,tr.frozen(net,t,path)[k:].cpu())
        net.train()
        delta=(op.logits(net,p,path)[k:].cpu().float()-oldz.float()).norm().item()
        assert 0<delta<float("inf")
    checks(net,params,opt)
    append(out/"steps.jsonl",dict(batch=num,seed=42+4*(num-1),n=4,lr=opt.param_groups[0]["lr"],clip=1,
        loss=sum(losses),accepted=controls,ce_norm=cn,kl_norm=kn,cosine=cosine,grad=grad,joint_check=theoretical,
        student_change=change,anchor_logit_change=delta,teacher_gradients=0,teacher_equal=True,
        before=start,after=finish,tensors_changed=int((diff>0).sum()),effective_tokens=sum(map(len,ss))))
    print("updated",num,controls,grad,change,finish[:10],flush=True)

def train(model,tok,rows,params,parent,out,arm,smoke):
    cfg=json.loads(Path("bind.json").read_text("utf8"))
    torch.use_deterministic_algorithms(True)
    assert torch.are_deterministic_algorithms_enabled() and os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    assert arm=="joint" and len(rows)==(4 if smoke else 128)
    assert not any(isinstance(m,torch.nn.Dropout) and m.p for m in model.modules())
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
    (out/"wire").mkdir()
    for j in range(0,len(rows),4):
        step(model,tok,rows[j:j+4],params,opt,out,cfg,j//4+1)
    norms=warm.audit(model,parent,initial=False)
    model.eval()
    model.save_pretrained(out/"adapter",selected_adapters=["default"])
    with torch.no_grad():
        p=op.ids(tok,rows[0]["public"])
        s=json.loads((out/"rollouts.jsonl").read_text("utf8").splitlines()[0])["tokens"]
        old=op.logits(model,p,s)
        model.load_adapter(out/"adapter",adapter_name="test")
        model.set_adapter("test");model.eval()
        assert torch.equal(old,op.logits(model,p,s)),"saved adapter reload"
    (out/"reloaded.json").write_text(json.dumps(dict(exact=True,arm=cfg["key"],steps=len(rows)//4,deterministic=True)))
    return len(rows)//4,norms
