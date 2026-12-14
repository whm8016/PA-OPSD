"""Next-token decisions from two readings by one frozen teacher."""
import torch


@torch.no_grad()
def weights(gold, draft, tokens, mode, scale=0.5):
    """A token must lose to a credible alternative, not merely be surprising."""
    assert gold.shape == draft.shape and len(tokens) == len(gold) > 0
    assert mode in {'plain', 'error', 'fork', 'fixed', 'sft'} and 0 <= scale < 1
    p, q = (z.float().softmax(-1) for z in (gold, draft))
    row = torch.arange(len(tokens), device=p.device)
    y = torch.as_tensor(tokens, device=p.device)
    # Avoid spending supervision on a stylistic fork when the positive
    # teacher does not actually prefer its own alternative to the draft.
    v = p.argmax(dim=-1)
    gap = (p[row, v] - p[row, y]).clamp_min(0)
    reverse = (q[row, y] - q[row, v]).clamp_min(0)
    conflict = torch.minimum(gap, reverse)
    # Frontier: suppress propagation of a single early change through a run
    # of adjacent conflicts. Start over on a shared token.
    prev = torch.cat((conflict.new_zeros(1), conflict[:-1]))
    priority = conflict * (1 - prev)
    if mode == 'error':
        priority = gap * (1 - torch.cat((gap.new_zeros(1), gap[:-1])))
    if mode in ('plain', 'sft'):
        priority.zero_()
    uniform = torch.full_like(gap, 1 / len(tokens))
    w = uniform if priority.sum().item() <= 1e-6 else (
        (1 - scale) * uniform + scale * priority / priority.sum())
    assert torch.allclose(w.sum(), w.new_tensor(1.0), atol=1e-5)
    return p, w, dict(w=w, conflict=conflict, gap=gap, reverse=reverse, alt=v)
