"""One-step action supervision for the audited three-action program only."""

import torch
from torch.nn import functional as F


def targets_for(logits, label, mode):
    if (
        logits.ndim != 2
        or logits.shape != (len(label), 3)
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("invalid teacher action logits")
    mode = mode.removesuffix("Balanced")
    p = logits.detach().softmax(-1)
    hard = F.one_hot(label, 3).to(p)
    if mode == "sft":
        return hard
    if mode == "repair":
        return torch.where((p.argmax(1) != label)[:, None], hard, p)
    if mode == "uniform":
        return p
    raise ValueError(mode)


def weights_for(labels, mode, like):
    if labels.shape != (6,) or int((labels == 2).sum()) != 1:
        raise ValueError("Expected one missing-history view in six")
    weights = torch.ones_like(labels, dtype=like.dtype)
    if mode.endswith("Balanced"):
        weights[labels == 2] = 2.5
    return weights / weights.sum()
