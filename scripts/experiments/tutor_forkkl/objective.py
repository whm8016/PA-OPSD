"""A matched no-edit reference defines a nonnegative training target."""
import torch
@torch.no_grad()
def move(p,c,r):
    assert p.shape==c.shape==r.shape and p.ndim==2 and not any(t.requires_grad for t in (p,c,r))
    gain=(r-c).clamp_min(0)
    take=torch.minimum(p,(c-r).clamp_min(0))
    available=take.sum(-1,keepdim=True)
    demand=gain.sum(-1,keepdim=True)
    transfer=torch.where(demand>1e-20,available,0.)
    y=p-torch.where(demand>1e-20,take,0.)+gain*(transfer/demand.clamp_min(1e-20))
    assert y.min()>=0 and (y.sum(-1)-1).abs().max()<1e-5
    return y,transfer.squeeze(-1)
def step_loss(student,y):
    z=student.float();z.retain_grad()
    assert z.requires_grad and not y.requires_grad and z.shape==y.shape
    logp=z.log_softmax(-1)
    loss=(torch.special.xlogy(y,y)-y*logp).sum(-1).mean()
    assert torch.isfinite(loss) and loss>=-1e-5
    (loss/2).backward()
    with torch.no_grad():
        err=float((z.grad-(logp.exp()-y)/(len(z)*2)).abs().max())
        assert err<1e-6
        return dict(error=err,tokens=len(z),loss=float(loss.detach()),grad=float(z.grad.norm()),
            direct=int((z.grad.norm(dim=-1)>0).sum()),first=float(z.grad[0].norm()),last=float(z.grad[-1].norm()))
