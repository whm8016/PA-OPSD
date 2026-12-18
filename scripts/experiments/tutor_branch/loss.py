"""One omitted pupil has no direct loss. All other coefficients stay fixed."""
import torch.nn.functional as F
def masked(z,y,active):
    assert z.ndim==3 and z.shape[:2]==y.shape and active.shape==(len(y),)
    assert len(y)==4 and (active==1).sum()>=3 and (active.eq(0)|active.eq(1)).all()
    counts=y.ne(-100).sum(1)
    assert (counts>0).all()
    per=F.cross_entropy(z.transpose(1,2),y,reduction='none').sum(1)/counts
    return (per*active).mean(),per
