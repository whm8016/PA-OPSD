"""Shared-prefix replay conditioned on a missed, teacher-verified arithmetic edit."""
import torch
from torch.nn import functional as F

def correction(x,seq,j,check,exact,focus):
    # CE at verified response positions. The extra weight is allocated only
    # when the on-policy trajectory provided no direct edit supervision.
    assert 0<=j<len(seq)
    ce=F.cross_entropy(x.float(),torch.as_tensor(seq,device=x.device),reduction='none')
    with torch.no_grad():
        reliable=(check[0]>0)&(check[0]-check[1]>.693147)
        missing=~exact.any()
        gate=(missing & reliable).float() if focus else torch.zeros_like(check[0])
        w=torch.ones_like(ce)
        w[j]+=gate*len(seq)*.5
    return (ce*w).sum()/w.sum(),dict(ce=ce.detach(),w=w,reliable=reliable,missing=missing,gate=gate)
