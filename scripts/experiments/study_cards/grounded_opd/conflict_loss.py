"""Frozen teachers on one on-policy prefix. No gradient through the intervention."""
import torch


@torch.no_grad()
def coefficients(student, example_teacher, without_example, mode):
    assert student.shape == example_teacher.shape == without_example.shape
    assert not example_teacher.requires_grad and not without_example.requires_grad
    assert mode in ("project", "shift", "position")
    p = student.float().softmax(-1)
    q = example_teacher.float().softmax(-1)
    other = without_example.float().softmax(-1)
    a, b = p - q, p - other
    dot = (a * b).sum(-1)
    norm = b.square().sum(-1)
    raw = torch.where(dot < 0, -dot / (norm - dot).clamp_min(1e-30), 0.)
    assert torch.isfinite(raw).all() and (raw >= 0).all() and (raw <= 1).all()
    if mode == "shift":
        alpha = raw.roll(len(raw) // 2)
    elif mode == "position":
        alpha = torch.zeros_like(raw)
    else:
        alpha = raw
    corrected = torch.lerp(q, other, alpha[:, None])
    after = ((p - corrected) * b).sum(-1)
    if mode == "project":
        assert after.min().item() > -5e-7
    if mode == "position":
        fraction = (torch.arange(len(raw), device=p.device) + .5) / len(raw)
        weight = (.25 + .75 * torch.sigmoid((fraction - .30) / .10)) / len(raw)
    else:
        weight = torch.ones_like(raw)
        weight[:8] = 3
        weight /= weight.sum()
    trace = dict(dot=dot.tolist(), norm=norm.tolist(), after=after.tolist(),
                 alpha=alpha.tolist(), weight=weight.tolist())
    return corrected, weight, trace


def objective(student, example_teacher, without_example, mode):
    target, weight, trace = coefficients(student, example_teacher, without_example, mode)
    logp = student.float().log_softmax(-1)
    # xlogy keeps zero-mass terms finite. Teachers and the local gate are detached.
    loss = ((torch.xlogy(target, target) - target * logp).sum(-1) * weight).sum()
    return loss, target, weight, trace
