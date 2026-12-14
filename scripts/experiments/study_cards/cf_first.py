"""Distribution of the first discrepancy under stepwise maximal coupling."""
import torch

@torch.no_grad()
def first_credit(pos,neg,alpha):
    assert 0<=alpha<=1 and pos.ndim==2 and neg.shape==pos.shape and len(pos)>0
    p=pos.float().softmax(-1)
    q=neg.float().softmax(-1)
    d=((p-q).abs().sum(-1)*.5).clamp(0,1)
    survival=torch.cat([d.new_ones(1),(1-d[:-1]).cumprod(0)])
    hit=d*survival
    uniform=torch.full_like(hit,1./len(hit))
    u=torch.where(hit.sum()>1e-6,hit/hit.sum().clamp_min(1e-6),uniform)
    w=uniform*(1-alpha)+alpha*u
    assert torch.allclose(w.sum(),w.new_tensor(1.),atol=1e-5)
    return p,w,dict(tv=d,survival=survival,w=w)
