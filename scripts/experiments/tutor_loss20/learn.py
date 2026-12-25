"""Instrument the exact archived joint training loop; no changes to its sampler or CE."""
import json
import math
from pathlib import Path
from unittest.mock import patch
import torch
import original as ref

def train(model,tok,rows,params,parent,out,arm,smoke):
    torch.use_deterministic_algorithms(True)
    assert torch.are_deterministic_algorithms_enabled()
    cfg=json.loads(Path("bind.json").read_text("utf8"))
    method=cfg["method"]
    assert arm=="joint" and method in ("forward3","forward","reverse","jsd","jsd4")
    assert not any(isinstance(m,torch.nn.Dropout) and m.p for m in model.modules())
    orig_kl=ref.bridge.loss_fn
    orig_ce=ref.losses
    orig_step=ref.step
    phase=None
    stats={}
    groups={}
    def ce(*args):
        nonlocal phase
        phase="ce"
        return orig_ce(*args)
    def objective(y,t,kind):
        nonlocal phase
        phase="kd"
        assert kind=="forward" and y.requires_grad and not t.requires_grad
        n=len(y)
        assert 0<n<=192 and y.shape==t.shape
        if method=="forward3":
            loss=orig_kl(y,t,"forward")
        elif method in ("forward","reverse"):
            loss=ref.op.divergence(y,t,method+"_kl")
        else:
            loss=ref.op.divergence(y,t,"jsd")*(4 if method=="jsd4" else 1)
        # Same first-step inputs for all losses. Check the actual gradient before casting.
        if stats["number"]==1:
            with torch.no_grad():
                ls=y.detach().float().log_softmax(-1)
                lt=t.detach().float().log_softmax(-1)
                s=ls.exp()
                a=(s-lt.exp())
                ww=torch.ones(n,device=y.device)
                if method=="forward3":ww[:8]=3.
                if method=="reverse":
                    z=ls-lt
                    a=s*(z-(s*z).sum(-1,keepdim=True))
                elif method.startswith("jsd"):
                    z=ls-(torch.logaddexp(ls,lt)-math.log(2))
                    a=(2 if method=="jsd4" else .5)*s*(z-(s*z).sum(-1,keepdim=True))
                expected=(a*(ww/ww.sum()).unsqueeze(-1)*.125).to(y.dtype).float()
                def verify_direct(g):
                    err=(g.float()-expected).norm().item()/max(1e-18,expected.norm().item())
                    assert math.isfinite(err) and err<.012,err
                    stats["checks"].append(err)
                y.register_hook(verify_direct)
        return loss
    def observe(i,g):
        assert phase in groups
        groups[phase][i].add_(g.detach())
    def step(model,tok,batch,arm,opt,params,out,number):
        nonlocal stats,groups
        assert len(batch)==4 and len(opt.param_groups)==1
        og=opt.param_groups[0]
        assert og["lr"]==5e-5 and og["weight_decay"]==0
        assert list(map(id,og["params"]))==list(map(id,params))
        assert {id(q) for q in params}=={id(q) for n,q in model.named_parameters() if ".default." in n and ".lora_" in n}
        stats=dict(number=number,method=method,lr=og["lr"],seed=42+4*(number-1),batch=len(batch),checks=[],
                   deterministic=torch.are_deterministic_algorithms_enabled())
        groups={k:[torch.zeros_like(p,dtype=torch.float32) for p in params] for k in ("ce","kd")}
        hooks=[p.register_hook(lambda g,i=i:observe(i,g)) for i,p in enumerate(params)]
        before=[p.detach().clone() for p in params]
        try:
            orig_step(model,tok,batch,arm,opt,params,out,number)
        finally:
            for h in hooks:h.remove()
        with torch.no_grad():
            def dot(a,b):return torch.stack([torch.dot(x.flatten(),y.flatten()) for x,y in zip(a,b,strict=True)]).sum().item()
            a=groups["ce"]
            b=groups["kd"]
            u=math.sqrt(dot(a,a))
            v=math.sqrt(dot(b,b))
            d=dot(a,b)
            w=math.sqrt(sum(t for t in [u*u,v*v,2*d]))
            ch=math.sqrt(torch.stack([(p-p0).float().square().sum() for p,p0 in zip(params,before,strict=True)]).sum().item())
            assert u>0 and v>0 and w>0 and ch>0
            assert number!=1 or len(stats["checks"])==4
            assert all(int(opt.state[p]["step"].item())==number for p in params)
            assert all(p.grad is None for n,p in model.named_parameters() if ".default." not in n)
            stats.update(ce_norm=u,kd_norm=v,cosine=d/(u*v),joint_norm=w,student_change=ch,
                         step=number,student_tensors=len(params),teacher_gradients=0)
            ref.append(out/"supervision.jsonl",stats)
        groups={}
    with patch.object(ref,"losses",ce),patch.object(ref.bridge,"loss_fn",objective),patch.object(ref,"step",step):
        return ref.train(model,tok,rows,params,parent,out,arm,smoke)
