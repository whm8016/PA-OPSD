"""Credit for an already correct continuation when its unsupported premise is removed."""
import torch
import torch.nn.functional as F
MODES=('ce','first','delta','shift')
def nll(logits,labels):
    assert logits.ndim==3 and logits.shape[:2]==labels.shape
    return F.cross_entropy(logits.reshape(-1,logits.size(-1)),labels.reshape(-1),reduction='none').view_as(labels)
@torch.no_grad()
def weights(clear,raw,mask,arm):
    assert arm in MODES and clear.shape==raw.shape==mask.shape and mask.dtype==torch.bool
    assert (mask.sum(1)>0).all() and torch.isfinite(clear).all() and torch.isfinite(raw).all()
    unif=mask.float()/mask.sum(1,keepdim=True)
    if arm=='ce':return unif
    diff=(clear-raw).clamp_min(0)*mask
    extra=unif.clone()
    for j,m in enumerate(mask):
        d=diff[j,m]
        if arm=='first':
            d=torch.zeros_like(d);d[0]=1
        if arm=='shift':d=d.roll(len(d)//2)
        if d.sum()>0:extra[j,m]=d/d.sum()
    return (unif+extra)*0.5
def objective(logits,labels,raw,arm):
    values=nll(logits,labels)
    w=weights(values.detach(),raw.detach(),labels.ne(-100),arm)
    assert w.requires_grad is False and torch.allclose(w.sum(1),torch.ones_like(w[:,0]))
    return (values*w).sum(1).mean(),w,values
