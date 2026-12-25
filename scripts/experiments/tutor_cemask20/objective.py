"""Copied verbatim next to the pinned GPU entrypoint. No model or optimizer here."""

import json
import math
from functools import cache
from pathlib import Path


@cache
def plans():
    cfg = json.loads(Path("bind.json").read_text("utf8"))
    assert (
        cfg["arm"] == "joint" and cfg["method"] == "forward3" and cfg["kind"] == "fit"
    )
    assert cfg["treatment"] in ("mask", "placebo")
    rows = [
        json.loads(line) for line in Path("mask.jsonl").read_text("utf8").splitlines()
    ]
    index = {x["id"]: x for x in rows}
    assert len(index) == len(rows) == 128 and sum(len(x["drop"]) for x in rows) == 275
    assert all(x["treatment"] == cfg["treatment"] for x in rows)
    return index


def validate_mask(plan, gold, text, offsets):
    n = len(gold)
    drop = plan["drop"]
    assert gold == plan["gold"] and gold[-1] == 151645 and len(offsets) == n - 1
    assert drop == sorted(set(drop)) and all(0 <= j < n - 1 for j in drop)
    assert len(drop) == len(plan["outside"])
    if plan["treatment"] == "mask":
        assert drop == plan["outside"]
    else:
        assert plan["treatment"] == "placebo" and not set(drop).intersection(
            plan["outside"]
        )
    for j, span, token in zip(drop, plan["offsets"], plan["strings"], strict=True):
        assert list(offsets[j]) == span and text[slice(*span)] == token
        assert len(token) == 1 and token.isdigit() == (plan["treatment"] == "mask")
    keep = [1] * n
    for j in drop:
        keep[j] = 0
    assert keep[-1] == 1 and sum(keep) == n - len(drop)
    return keep


def keep_for(x, gold, encoded):
    return validate_mask(plans()[x["id"]], gold, x["content"], encoded.offset_mapping)


def masked_losses(ce_logits, targets, keep, arm):
    import torch

    assert arm == "uniform"
    ce = torch.nn.functional.cross_entropy(ce_logits.float(), targets, reduction="none")
    # Match the exact all-ones coefficient of B0, including floating-point reduction.
    weight = 1 - 0.5 * torch.ones_like(ce).mean().item()
    k = int(keep.sum().item())
    assert k > 0 and len(keep) == len(ce) and abs(weight - 0.5) <= 3e-8
    values = ce * keep.float()
    loss = values.mean() if k == len(ce) else values.sum() / k
    return 0.5 * loss, weight


def trace_direct(logits, gold, keep, batch_size, loss):
    """Check every gradient coordinate against analytic dCE/dz on the actual logits."""
    import torch

    assert batch_size == 4 and len(logits) == len(gold) == len(keep) and keep[-1] == 1
    n, k = len(gold), sum(keep)
    assert k > 0 and set(keep) <= {0, 1}
    with torch.no_grad():
        device = logits.device
        idx = torch.tensor(gold, device=device)[:, None]
        active = torch.tensor(keep, device=device)[:, None]
        logp = logits.detach().float().log_softmax(-1)
        per = -logp.gather(1, idx)[:, 0]
        unmasked = logp.exp_()
        # expm1 avoids a second loss of precision on nearly certain targets.
        unmasked.scatter_(1, idx, (-per).expm1()[:, None])
        expected = (unmasked * active * (0.5 / batch_size / k)).to(logits.dtype).float()
        direct = logits.grad.float()
        err = (direct - expected).norm(dim=-1)
        ref = expected.norm(dim=-1)
        diff = err.norm().item() / max(1e-18, ref.norm().item())
        norm = direct.norm(dim=-1)
        target = direct.gather(1, idx)[:, 0]
        assert math.isfinite(diff) and diff < 0.012 and norm.max().item() > 0
        assert (target <= 0).all().item()
        assert (norm * (1 - active[:, 0])).sum().item() == 0
        # The actual fp32 backward may subtract probabilities rounded to one.
        rounding = 2 * torch.finfo(torch.float32).eps * 0.5 / batch_size / k
        assert (err <= 0.012 * ref + rounding).all().item()
        full = (unmasked * (0.5 / batch_size / n)).to(logits.dtype).float()
        retained = (
            sum(v for v, b in zip(per.tolist(), keep, strict=True) if b) * 0.5 / k
        )
        assert math.isclose(loss.item(), retained, rel_tol=1e-5, abs_tol=1e-8)
        return {
            "n": n,
            "k": k,
            "ratio": n / k,
            "error": diff,
            "loss_by_token": per.tolist(),
            "target": target.tolist(),
            "norm": norm.tolist(),
            "expected_norm": ref.tolist(),
            "error_by_token": err.tolist(),
            "full_norm": full.norm(dim=-1).tolist(),
            "full_target": full.gather(1, idx)[:, 0].tolist(),
            "dtype": str(logits.dtype),
        }
