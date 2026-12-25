"""Per-person reduction. A prefix is context; only explicitly selected output logits have a direct target."""
import torch

def objective(z,cut,coef,kind,targets=None,teacher=None,group=4):
    assert z.ndim==2 and z.requires_grad and coef>0 and group>0 and 0<=cut<len(z)
    active=z[cut:]
    assert kind in ("ce","kl")
    if kind=="ce":
        assert len(targets)==len(z) and teacher is None
        goal=torch.tensor(targets[cut:],device=z.device,dtype=torch.long)
        raw=torch.nn.functional.cross_entropy(active.float(),goal,reduction="mean")
    else:
        assert not teacher.requires_grad and teacher.shape==active.shape and targets is None
        student_log=active.float().log_softmax(-1)
        teacher_log=teacher.detach().float().log_softmax(-1)
        raw=(teacher_log.exp()*(teacher_log-student_log)).sum(-1).mean()
    assert torch.isfinite(raw)
    return raw,raw*(coef/group)

@torch.no_grad()
def inspect_gradient(z,cut,coef,kind,targets=None,teacher=None,group=4):
    active=z[cut:]
    g=z.grad
    assert g is not None and torch.isfinite(g).all() and torch.count_nonzero(g[:cut])==0
    expected=active.float().softmax(-1)
    if kind=="ce":
        goal=torch.tensor(targets[cut:],device=z.device,dtype=torch.long)
        expected[torch.arange(len(active),device=z.device),goal]-=1
    else:
        assert not teacher.requires_grad and teacher.shape==active.shape
        expected-=teacher.float().softmax(-1)
    expected=(expected*(coef/group/len(active))).to(z.dtype).float()
    real=g[cut:].float()
    diff=(real-expected).norm().item()
    denom=expected.norm().item()
    err=diff/max(denom,1e-12)
    assert err<.015 or diff<2e-7,(err,diff,denom)
    assert real.norm().item()>0, "zero direct supervision"
    return dict(weights=coef,cut=cut,count=len(active),masked=cut,gradient=g.float().norm(dim=-1).tolist(),
                relative=err,absolute=diff,logit_norm=real.norm().item(),at_cut=real[0].norm().item(),
                shape=list(z.shape))
