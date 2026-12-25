"""Full-vocabulary conditional divergences on fixed sampled prefixes."""
import math

MODES = dict(A="ce", B="forward", E="forward", R="reverse", H="entropy_mix")
TAU = 0.8


def objective(y, ref, arm):
    import torch
    assert y.ndim == 2 and y.shape == ref.shape and len(y) and not ref.requires_grad
    assert arm in ("B", "E", "R", "H")
    lp = ref.float().log_softmax(-1)
    lq = y.float().log_softmax(-1)
    p = lp.exp()
    h = -(p * lp).sum(-1)
    f = (p * (lp - lq)).sum(-1)
    r = (lq.exp() * (lq - lp)).sum(-1)
    if arm == "H":
        loss = torch.where(h > TAU, (f + r) * .5, r)
    else:
        loss = r if arm == "R" else f
    stats = dict(mode=MODES[arm], entropy=h.tolist(), high=int((h > TAU).sum().item()),
                 forward=f.detach().tolist(), reverse=r.detach().tolist())
    return loss.mean(), stats


def check_gradient(y, ref, arm, stats):
    """Independent logit derivative, including example and branch coefficients."""
    import torch
    n = len(y)
    scale = .5 / (4*n)
    with torch.no_grad():
        grad = y.grad.float()
        assert torch.isfinite(grad).all() and ref.grad is None
        errors, norms = [], []
        for start in range(0, n, 24):
            sl = slice(start, start+24)
            a, b = ref[sl].float(), y[sl].float()
            p, q = a.softmax(-1), b.softmax(-1)
            # Centering eliminates both log-partition functions.
            delta = b - a
            reverse = q * (delta - (q*delta).sum(-1, keepdim=True))
            forward = q - p
            if arm == "H":
                h = torch.tensor(stats["entropy"][sl], device=y.device)
                g = torch.where((h > TAU)[:, None], .5*(forward + reverse), reverse)
            else:
                g = reverse if arm == "R" else forward
            g.mul_(scale)
            norms.append(g.norm())
            errors.append((grad[sl]-g).norm())
        norm, err = torch.stack(norms).norm().item(), torch.stack(errors).norm().item()
        floor = 64 * torch.finfo(torch.float32).eps * scale * math.sqrt(n)
        assert math.isfinite(norm) and err <= .012*norm + floor, (norm, err, floor)
        return dict(kl_error_abs=err, kl_expected_norm=norm, kl_floor=floor,
                    kl_gradient=grad.norm(dim=-1).tolist())


def verify_stats(z, arm):
    data = z["divergence"]
    n = len(z["tokens"])
    assert data["mode"] == MODES[arm] and n > 0
    triplets = list(zip(data["entropy"], data["forward"], data["reverse"], strict=True))
    assert len(triplets) == n
    assert all(math.isfinite(t) and t >= -1e-5 for row in triplets for t in row)
    # TAU = 0.8 rounds upward in FP32. Compare with the same representable value.
    import struct
    threshold, = struct.unpack("f", struct.pack("f", TAU))
    assert data["high"] == sum(h > threshold for h, _, _ in triplets)
    values = [f if arm in ("E", "B") else
              ((r+f)/2 if arm == "H" and h > threshold else r) for h,f,r in triplets]
    assert math.isclose(z["kl"], sum(values)/n, abs_tol=1e-6, rel_tol=2e-6)
    return data["high"]
