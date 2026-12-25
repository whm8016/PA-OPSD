"""Equal-example CE and KL. Inputs are the predictive rows including the last prompt position."""
import torch
import torch.nn.functional as F

def direct(logits, labels, active, scale, teacher=None, backward=True, trace=False):
    assert 0<scale<=1 and labels.shape==active.shape==logits.shape[:2]
    assert active.dtype==torch.bool and active.any(1).all() and active[:,-1].all()
    assert logits.requires_grad and logits.dtype==torch.float32
    assert teacher is None or (not teacher.requires_grad and teacher.shape==logits.shape)
    count=active.sum(-1)
    weights=active.float()/(count.unsqueeze(-1)*labels.shape[0])
    flat=logits.reshape(-1,logits.shape[-1])
    logits.retain_grad()
    if teacher is None:
        per=F.cross_entropy(flat,labels.flatten(),reduction='none').reshape_as(labels)
        t=None
    else:
        logt=teacher.detach().float().log_softmax(-1)
        t=logt.exp()
        per=(t*(logt-flat.log_softmax(-1).reshape_as(logits))).sum(-1)
    val=(per*weights).sum()*scale
    assert torch.isfinite(val)
    if not backward:return val
    val.backward()
    with torch.no_grad():
        p=logits.detach().softmax(-1)
        expected=p.clone()
        if t is None:expected.scatter_add_(2,labels.unsqueeze(-1),-torch.ones_like(labels,dtype=p.dtype).unsqueeze(-1))
        else:expected.sub_(t)
        expected.mul_((scale*weights).unsqueeze(-1))
        diff=float((logits.grad-expected).abs().amax())
        assert diff<=2.e-6 and torch.isfinite(logits.grad).all()
        assert not torch.count_nonzero(logits.grad[~active])
        def target(x):return x.gather(2,labels[:,:,None]).squeeze(-1)
        grad=target(logits.grad)
        size=logits.grad.norm(dim=-1)
        detail=dict(direct_nonzero=int(size[active].count_nonzero()),n=int(active.sum()),
                    masked=int((~active).sum()),error=diff,weighted=float(val),loss=val.item()/scale,
                    scale=scale,count=count.tolist(),row_losses=((per*active).sum(-1)/count).tolist(),
                    student_top=logits.argmax(-1).tolist(),
                    teacher_top=teacher.argmax(-1).tolist() if t is not None else None,
                    exact_eos=[int(x[-1]) for x in labels],grad_last=size[:,-1].tolist(),
                    norm=logits.grad.norm().item())
        if trace:
            detail.update(labels=labels.tolist(),mask=active.tolist(),p=target(p).tolist(),
                          target=target(t).tolist() if t is not None else torch.ones_like(grad).tolist(),
                          action_grad=grad.tolist(),position_norm=size.tolist(),per=per.tolist())
        return detail
