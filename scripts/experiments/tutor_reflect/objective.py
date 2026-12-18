"""Forward KL at actual student actions. No direct gradient on an expert-written completion."""
def forward_kl(student,teacher,scale):
    import torch
    assert student.ndim==2 and student.shape==teacher.shape and student.requires_grad
    assert not teacher.requires_grad and scale>0
    z=student.float()
    p=z.log_softmax(dim=-1)
    q=teacher.float().log_softmax(dim=-1).detach()
    target=q.exp()
    losses=(target*(q-p)).sum(dim=-1)
    z.retain_grad()
    obj=losses.mean()/scale
    assert torch.isfinite(obj)
    obj.backward()
    with torch.no_grad():
        expect=(p.exp()-target)/(len(z)*scale)
        err=(z.grad-expect).abs().max().item()
        assert err<1e-6
        return dict(loss=float(losses.detach().mean()),tokens=len(z),error=err,
            first_grad=float(z.grad[0].norm()),last_grad=float(z.grad[-1].norm()),grad=float(z.grad.norm()),
            entries=int((z.grad.norm(dim=-1)>0).sum()),match=int((p.argmax(-1)==q.argmax(-1)).sum()))
