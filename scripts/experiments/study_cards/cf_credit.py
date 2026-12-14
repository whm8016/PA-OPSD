"""Signed probability transport on evidence shared by teacher lead and public past."""
import torch

def target(logits, generic, allowed, scale):
    with torch.no_grad():
        p=logits.float().softmax(-1)
        q=generic.float().softmax(-1)
        assert p.shape==q.shape and scale>=0
        ix=torch.as_tensor(allowed,device=p.device,dtype=torch.long)
        assert len(set(allowed))==len(allowed)
        pos=(p[:,ix]-q[:,ix]).clamp_min(0)
        mass=pos.sum(-1)
        extra=scale*pos
        y=p.clone()
        y[:,ix]+=extra
        y/=1+scale*mass[:,None]
        assert torch.allclose(y.sum(-1),torch.ones_like(mass),atol=1e-5)
        return y,dict(evidence_p=p[:,ix],evidence_q=q[:,ix],boost=scale*mass/(1+scale*mass),
                      moved=mass,shift=(y-p).abs().sum(-1)*.5)

def divergence(student,tgt):
    s=student.float().log_softmax(-1)
    return (tgt*(tgt.clamp_min(1e-30).log()-s)).sum(-1)
