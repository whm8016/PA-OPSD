"""Isolated, per-position gradients. The model is outside this graph."""
import math
import torch


def fields(student, teacher):
    assert not student.requires_grad and not teacher.requires_grad
    assert student.ndim==2 and student.shape==teacher.shape and student.size(-1)>=16
    s=student.float().log_softmax(-1)
    t=teacher.float().log_softmax(-1)
    p=s.exp()
    q=t.exp()
    ent=-(q*t).sum(-1)
    h=ent>.8
    a,i=t.topk(16,dim=-1)
    head=torch.zeros_like(q).scatter(-1,i,a.softmax(-1))
    def project(v):
        return p*(v-(p*v).sum(-1,keepdim=True))
    r=project(s-t)
    g=dict(forward=p-q,reverse=r,js=.5*project(s-(torch.logaddexp(s,t)-math.log(2))),
           entropy=r+h[:,None]*(p-head))
    return s,t,ent,g


def check(student, teacher, g):
    # All backwards here use a clone, never a weight or a live model tensor.
    assert not student.requires_grad and not teacher.requires_grad
    with torch.enable_grad():
        raw=student.detach().float().clone().requires_grad_(True)
        s=raw.log_softmax(-1)
        t=teacher.detach().float().log_softmax(-1)
        p=s.exp()
        q=t.exp()
        h=-(q*t).sum(-1)>.8
        top,ix=t.topk(16,dim=-1)
        top=top.log_softmax(-1)
        m=torch.logaddexp(s,t)-math.log(2)
        r=(p*(s-t)).sum()
        losses=dict(forward=(q*(t-s)).sum(),reverse=r,js=(p*(s-m)+q*(t-m)).sum()*.5,
                    entropy=r+(h[:,None]*top.exp()*(top-s.gather(-1,ix))).sum())
        err={k:(torch.autograd.grad(loss,raw,retain_graph=True)[0]-g[k]).abs().max().item()
             for k,loss in losses.items()}
    assert max(err.values())<.00002 and all(math.isfinite(v) for v in err.values())
    return err


def readout(student,teacher,target,independent=False):
    assert 0<len(target)==len(student)
    s,t,h,g=fields(student,teacher)
    i=torch.as_tensor(target,device=s.device)[:,None]
    p=s.exp()
    def get(mat):
        return mat.gather(1,i).squeeze(1)
    values={}
    for kind,grad in g.items():
        # d log p(y) after an independent logit update z <- z - a g at a=0.
        z=-get(grad)
        delta=z+(p*grad).sum(-1)
        values[kind]=dict(observed=z.tolist(),logp_direction=delta.tolist(),
                          joint_direction=delta.sum().item(),norm=grad.norm(dim=-1).tolist())
    return dict(student=get(s).tolist(),teacher=get(t).tolist(),entropy=h.tolist(),gradient=values,
                checked=check(student,teacher,g) if independent else {})
