"""Supervise only expert continuation at student-generated prefix. Reuse audited uploader and checkpoint code."""
import torch
from unittest.mock import patch
import original as ref

def masked(logits,labels,keep):
    assert keep.ndim==labels.ndim==1 and keep.shape==labels.shape and len(logits)==len(keep)
    assert ((keep==1)|(keep==0)).all() and keep.sum()>0
    vals=torch.nn.functional.cross_entropy(logits.float(),labels,reduction="none")
    return (vals*keep.float()).sum()/keep.sum()

def step(model,tok,batch,arm,opt,params,out,number):
    opt.zero_grad(set_to_none=True)
    model.train()
    assert opt.param_groups[0]["lr"]==5e-5
    old=[p.detach().clone() for p in params]
    lengths=[]
    for i,x in enumerate(batch):
        p=ref.op.ids(tok,x["public"])
        g=x["gold"]
        k=x["keep"]
        assert 0<len(g)==len(k) and len(p)+len(g)<=32768
        s=ref.op.logits(model,p,g)
        s.retain_grad()
        labels=torch.tensor(g,device=s.device)
        keep=torch.tensor(k,device=s.device)
        loss=masked(s,labels,keep)
        (loss/len(batch)).backward()
        with torch.no_grad():
            norm=s.grad.float().norm(dim=-1)
            assert norm.max()>0 and torch.isfinite(norm).all() and (norm[keep==0]==0).all()
            err=None
            if number==1:
                diff=s.float().softmax(-1)
                diff[torch.arange(len(g),device=s.device),labels]-=1
                diff*=keep[:,None]/(keep.sum()*len(batch))
                err=float((s.grad.float()-diff).norm()/diff.norm())
                assert err<.012
                del diff
            if i==0:
                anchor=(p,g,s.detach().cpu(),norm.tolist(),ref.tr.frozen(model,p,g).cpu())
                model.train()
            ref.append(out/"rollouts.jsonl",dict(id=x["id"],prompt=p,tokens=g,keep=k,loss=loss.item(),ce_gradient=norm.tolist(),gradient_error=err))
        lengths.append(sum(k))
        del s,loss
    grad=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True).item()
    assert grad>0
    opt.step()
    with torch.no_grad():
        p,g,before,direct,base=anchor
        assert torch.equal(base,ref.tr.frozen(model,p,g).cpu())
        model.train()
        delta=float((before.float()-ref.op.logits(model,p,g).cpu().float()).norm())
        change=float(torch.stack([(p-p0).float().square().sum() for p,p0 in zip(params,old)]).sum().sqrt())
        assert delta>0 and change>0 and all(int(opt.state[p]["step"])==number for p in params)
        assert all(p.grad is None for n,p in model.named_parameters() if ".default." not in n)
    ref.append(out/"steps.jsonl",dict(batch=number,active_groups=len(batch),tokens=sum(lengths),updated=True,grad=grad,logit_delta=delta,direct_grad=direct,base_equal=True,student_change=change,teacher_gradients=0))

def train(model,tok,rows,params,parent,out,arm,smoke):
    torch.use_deterministic_algorithms(True)
    with patch.object(ref,"step",step):
        return ref.train(model,tok,rows,params,parent,out,arm,smoke)
