"""Two supervised views at one online digit branch. No second generation."""
import json
import torch
from .branch import local_objective
from ..grounded_opd.align import fields


def swap(public, choices, slot, table):
    system, user = public
    head, card, end = fields(user["content"])
    history = list(card["可引用历史"])
    prefix = slot["prefix"]
    pos, neg = set(slot["pos"]), set(slot["neg"])
    assert pos and neg and pos.isdisjoint(neg)
    candidates = []
    for j, s in enumerate(history):
        q = s.splitlines()[0][1:-1]
        if q not in choices or not q.startswith(prefix):
            continue
        token = table[q[len(prefix)]]
        assert token in pos | neg and (not choices[q] or token in pos)
        candidates.append((j, token in pos))
    i, is_positive = candidates[0]
    other = next(j for j, positive in candidates if positive != is_positive)
    def update(items):
        info = dict(card, 可引用历史=items)
        content = head + "学情记录\n" + json.dumps(info,ensure_ascii=False) + "\n预测诊断：" + end
        return [system, dict(user, content=content)]
    assert update(history) == public
    history[i], history[other] = history[other], history[i]
    return update(history), (i, other)


def local_grad(z, gold, slot, batch):
    z.retain_grad()
    loss = local_objective(z, gold, slot, "evidence")
    positive, negative = slot["pos"], slot["neg"]
    with torch.no_grad():
        v = z.float()
        delta = torch.logsumexp(v[positive],0) - torch.logsumexp(v[negative],0)
        magnitude = torch.sigmoid(-delta) * (.005 / batch)
        expected = torch.zeros_like(v)
        expected[positive] = -magnitude * v[positive].softmax(0)
        expected[negative] = magnitude * v[negative].softmax(0)
    return loss, expected, delta.item()


def proof(z, parts, slot):
    loss, expected, delta = parts
    g = z.grad.float()
    error = (g-expected).abs().max().item()
    if not (torch.isfinite(g).all() and torch.isfinite(loss.detach()) and
            error <= max(1e-8, .007*expected.abs().max().item())):
        raise ValueError("local gradient mismatch")
    return dict(norm=g.norm().item(),loss=loss.item(),student=delta,error=error,
                pos_grad=g[slot["pos"]].tolist(),neg_grad=g[slot["neg"]].tolist())


def backward(y, ref, kl, slot, arm, batch, second=None, positions=None):
    if arm not in ("repeat","swap") or ref.requires_grad or not y.requires_grad or batch < 1:
        raise ValueError("bad treatment")
    if slot is None:
        if second is not None:
            raise ValueError("unexpected second view")
        (.5*kl/batch).backward()
        return .5*kl.item(), None
    k = slot["k"]
    first, teacher = y[k], ref[k]
    if second is None or not second.requires_grad or second.shape != first.shape:
        raise ValueError("second view missing")
    v1, v2 = (local_grad(z, teacher, slot, batch) for z in (first, second))
    value = .49*kl + .005*(v1[0]+v2[0])
    (value/batch).backward()
    a,b = proof(first,v1,slot), proof(second,v2,slot)
    pos,neg = slot["pos"],slot["neg"]
    t = teacher.float()
    gap = (torch.logsumexp(t[pos],0)-torch.logsumexp(t[neg],0)).item()
    return value.item(), dict(**slot,**a,teacher=gap,other=b,indices=list(positions))
