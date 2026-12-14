"""Pair the annotated first mistake with earlier correct steps of the same answer."""
import torch
from torch.nn import functional as F


def first_error_rank(logits, labels, valid):
    """Return a response-balanced ranking loss and the number of supervised pairs."""
    error = valid & (labels == 0)
    if (error.sum(1) > 1).any():
        raise ValueError("expected at most one first error per answer")
    error_pos = error.long().argmax(1)
    columns = torch.arange(logits.shape[1], device=logits.device)
    pairs = valid & (labels == 1) & (columns < error_pos[:, None]) & error.any(1)[:, None]
    error_score = logits.gather(1, error_pos[:, None])
    per_pair = F.softplus(error_score - logits)
    counts = pairs.sum(1)
    loss = ((per_pair * pairs).sum(1) / counts.clamp_min(1)).mean()
    return loss, int(counts.sum())
