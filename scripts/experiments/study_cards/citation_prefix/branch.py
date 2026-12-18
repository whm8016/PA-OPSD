"""Find a causal decision in an already sampled trajectory. No future tokens in the gate."""

import re

CUE = re.compile(r"刚才|之前|以前|做对|做过|还记得|你在|上次|回忆|复习|刚刚|刚做|先前")
CAVEAT = re.compile(
    r"错|困难|难题|没做|失误|卡住|不会|没算|不对|失败|没能|没答|不太|没通过"
)


def gate(start):
    return bool(CUE.search(start) and not CAVEAT.search(start))


def locate(tokens, decode, table, choices):
    """k is the predicted digit's index in tokens, and len(prompt)+k-1 in the causal input."""
    if not choices or set(choices.values()) != {0, 1}:
        return None
    start = ""
    for k in range(1, min(48, len(tokens) - 1) + 1):
        start = decode(tokens[:k])
        if "[" in start:
            if not (start.endswith("[") and start.count("[") == 1 and gate(start[:-1])):
                return None
            break
    else:
        return None
    j = k
    prefix = ""
    reverse = {v: k for k, v in table.items()}
    while j < len(tokens):
        eligible = [q for q in choices if q.startswith(prefix)]
        if not eligible or prefix in choices:
            return None
        all_next = {q[len(prefix)] for q in eligible}
        yes = {q[len(prefix)] for q in eligible if choices[q]}
        no = all_next - yes
        if yes and no:
            return dict(
                k=j,
                open=k,
                lexical=start,
                prefix=prefix,
                pos=[table[d] for d in sorted(yes)],
                neg=[table[d] for d in sorted(no)],
            )
        if not yes or not any(not choices[q] for q in eligible):
            return None
        # No split yet. Extend by one digit that the student actually emitted.
        if tokens[j] not in reverse:
            return None
        prefix += reverse[tokens[j]]
        j += 1
    return None


def digits(encode):
    ids = {str(k): encode(str(k)) for k in range(10)}
    if not (
        all(len(v) == 1 for v in ids.values())
        and len({v[0] for v in ids.values()}) == 10
    ):
        raise ValueError("single token digits required")
    return {k: v[0] for k, v in ids.items()}


def local_objective(z, ref, record, arm):
    """Full teacher distribution or marginal likelihood of the branches with a success."""
    import torch

    if arm not in ("evidence", "teacher"):
        raise ValueError(arm)
    if ref.requires_grad or z.ndim != 1 or ref.shape != z.shape:
        raise ValueError("teacher or logit shape")
    x = z.float()
    if arm == "teacher":
        t = ref.float().log_softmax(-1)
        return (t.exp() * (t - x.log_softmax(-1))).sum()
    yes, no = record["pos"], record["neg"]
    if not yes or not no or len(set(yes + no)) != len(yes + no):
        raise ValueError("invalid branches")
    # log(1+exp(logsumexp(negative)-logsumexp(positive))), stable for confident outputs.
    gap = torch.logsumexp(x[no], dim=0) - torch.logsumexp(x[yes], dim=0)
    return torch.nn.functional.softplus(gap)


def backward(y, ref, main, record, arm, batch):
    """Retain the row used only by the local branch so its actual gradient is observable."""
    import torch

    if arm not in ("evidence", "teacher") or ref.requires_grad or batch < 1:
        raise ValueError("configuration")
    if record is None:
        (main * (0.5 / batch)).backward()
        return 0.5 * main.item(), None
    k = record["k"]
    row = y[k]
    row.retain_grad()
    target = ref[k]
    aux = local_objective(row, target, record, arm)
    value = 0.49 * main + 0.01 * aux
    (value / batch).backward()
    grad = row.grad.float()
    pos, neg = record["pos"], record["neg"]
    with torch.no_grad():
        s = row.float()
        t = target.float()
        if arm == "teacher":
            expected = (s.softmax(-1) - t.softmax(-1)) * (0.01 / batch)
        else:
            expected = torch.zeros_like(s)
            mass = torch.sigmoid(
                torch.logsumexp(s[neg], 0) - torch.logsumexp(s[pos], 0)
            )
            expected[pos] = -mass * s[pos].softmax(-1) * (0.01 / batch)
            expected[neg] = mass * s[neg].softmax(-1) * (0.01 / batch)
        assert torch.isfinite(grad).all() and torch.isfinite(aux.detach())
        error = (grad - expected).abs().max().item()
        if error > max(1e-8, 0.007 * expected.abs().max().item()):
            raise ValueError("local derivative mismatch")

        def gap(z):
            return (torch.logsumexp(z[pos], 0) - torch.logsumexp(z[neg], 0)).item()

        evidence = dict(
            **record,
            student=gap(s),
            teacher=gap(t),
            loss=aux.item(),
            norm=grad.norm().item(),
            pos_grad=grad[pos].tolist(),
            neg_grad=grad[neg].tolist(),
            error=error,
        )
    return value.item(), evidence
