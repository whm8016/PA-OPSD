"""CPU probes. Matching and historical pooling share parameters, never query answers."""

import re

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from torch import nn
from torch.nn import functional as F

from .features import answers

LABELS = ["Recall Failure", "Conceptual Gap", "Procedural Error", "Transfer Deficit"]


def norm(s):
    return " ".join(s.split())


def digits(s):
    return sorted(re.findall(r"\d+", s))


def weak(x, qs, ev, gold):
    # Q1 unique locator. Q2 weak set labels require support from both query and reference.
    labels = np.zeros((2, 200), dtype=np.float32)
    support = np.zeros(2, dtype=np.float32)
    modes = []
    for j, (z, q, a) in enumerate(zip(x, qs[:2], gold[:2], strict=True)):
        select = np.ones(len(z), bool)
        for k in [0, 2] if j == 0 else [0, 2, 4, 6]:
            if z[0, k]:
                select &= z[:, k + 1] > 0
        if not z[0, 0]:
            select[-1] = False
        ix = np.flatnonzero(select)
        if j == 0:
            if len(ix) == 1 and np.any(z[0, [0, 2]]):
                labels[j] = select
                support[j] = 1
                fields = answers(ev[ix[0]])
                mode = next((k for k, v in fields.items() if norm(v) == norm(a)), None)
                if mode is None and re.search("题干|题目内容|完整题目|原文", q):
                    mode = "stem"
                if mode:
                    modes.append((q, mode))
        elif 0 < len(ix) < 100 and np.any(z[0, [0, 2, 4]]):
            ls = [ev[i]["qid"] for i in ix]
            n = str(len(ls))
            if digits(a) == sorted([*ls, n]):
                mode = "both"
            elif digits(a) == sorted(ls):
                mode = "outcomes" if "正确" in a or "错误" in a else "list"
            elif digits(a) == [n] and re.search("几|多少|次数|数量|总数", q):
                mode = "count"
            else:
                continue
            if mode == "count" and (
                re.search(r"题号|编号|ID|列出", q) or re.search("正确率|比例|百分", q)
            ):
                continue
            labels[j] = select
            support[j] = 1
            modes.append((q, mode))
    if gold[2].startswith("Unknown"):
        modes.append((qs[2], "unknown"))
    return labels, support, modes


def intent(examples):
    # No question number/slot as input.
    x, y = zip(*examples)
    return make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True),
        LogisticRegression(C=10, class_weight="balanced", max_iter=500),
    ).fit(x, y)


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 1))
        self.pool = nn.Sequential(nn.Linear(24, 12), nn.Tanh(), nn.Linear(12, 4))
        self.head = nn.Sequential(
            nn.Linear(18 + 4 * 5, 24), nn.Tanh(), nn.Linear(24, 4)
        )

    def memory(self, x):
        return self.shared(x).squeeze(-1)

    def forward(self, z, x, valid):
        # pooling over all valid events, equal-time order never enters the input
        g = self.shared(x[:, :, :12])
        a = self.pool(x) + g
        w = F.softmax(a.masked_fill(~valid[:, :, None], -1e6), dim=1)
        values = x[:, :, [11, 12, 13, 16, 20]]
        return self.head(torch.cat([z, (w.transpose(1, 2) @ values).flatten(1)], 1))


def cross_pairs(y, groups):
    i, j = np.triu_indices(len(y), 1)
    keep = groups[i] == groups[j]
    return tuple(torch.as_tensor(v[keep]) for v in (i, j))


def pairloss(logits, y, ij):
    i, j = ij
    delta = logits[i] - logits[j]
    mask = y[i] != y[j]
    # Maximise margin across labels for discordant pairs, constrain drift for concordant pairs.
    margin = (delta.gather(1, y[i, None]) - delta.gather(1, y[j, None])).flatten()
    return torch.where(mask, F.softplus(-margin), 0.1 * delta.square().mean(1)).mean()


def train(seed, steps, train_input, y, groups, memory, pair, smoke=False):
    torch.manual_seed(seed)
    model = Readout()
    opt = torch.optim.Adam(model.parameters(), lr=0.018)
    z, x, valid = train_input
    target = torch.as_tensor(y)
    weight = (len(y) / 4 / torch.bincount(target)).sqrt()
    ij = cross_pairs(y, groups)
    assert len(ij[0])
    reports = []
    for step in range(steps):
        opt.zero_grad()
        d = model(z, x, valid)
        ce = F.cross_entropy(d, target, weight)
        cp = pairloss(d, target, ij)
        loss = ce + pair * cp
        ml = torch.tensor(0.0)
        if memory is not None:
            mx, t, k = memory
            logits = model.memory(mx)
            # each supervised question gets equal weight, balance positive/negative events
            pos = t / t.sum(2, keepdim=True).clamp(min=1)
            neg = (1 - t) / (1 - t).sum(2, keepdim=True).clamp(min=1)
            ml = (
                (F.softplus(-logits) * pos + F.softplus(logits) * neg).sum(2) * k
            ).sum() / k.sum()
            loss = loss + ml
        record = step in (0, steps - 1)
        if record:
            before = {n: p.detach().clone() for n, p in model.named_parameters()}
            direct = {
                name: float(
                    torch.autograd.grad(
                        term, model.shared[0].weight, retain_graph=True
                    )[0].norm()
                )
                for name, term in [("diag", ce), ("pair", cp), ("memory", ml)]
                if term.requires_grad
            }
            has_events = bool(x.any())
            assert min(direct.values()) > 0 if has_events else max(direct.values()) == 0
        loss.backward()
        assert torch.isfinite(loss)
        opt.step()
        if record:
            change = {
                n: float((p.detach() - before[n]).norm())
                for n, p in model.named_parameters()
            }
            assert change["head.0.weight"] > 0
            assert (change["shared.0.weight"] > 0) == has_events
            assert (change["pool.0.weight"] > 0) == has_events
            reports.append(
                {
                    "step": step + 1,
                    "diag": float(ce.detach()),
                    "pair": float(cp.detach()),
                    "memory": float(ml.detach()),
                    "direct_to_shared": direct,
                    "update": change,
                }
            )
    return model.eval(), reports


def memory_only(seed, steps, memory):
    torch.manual_seed(seed)
    model = Readout()
    opt = torch.optim.Adam(model.shared.parameters(), lr=0.018)
    mx, t, k = memory
    reports = []
    for step in range(steps):
        opt.zero_grad()
        logits = model.memory(mx)
        pos = t / t.sum(2, keepdim=True).clamp(min=1)
        neg = (1 - t) / (1 - t).sum(2, keepdim=True).clamp(min=1)
        ml = (
            (F.softplus(-logits) * pos + F.softplus(logits) * neg).sum(2) * k
        ).sum() / k.sum()
        ml.backward()
        before = model.shared[0].weight.detach().clone()
        opt.step()
        if step in (0, steps - 1):
            reports.append(
                {
                    "step": step + 1,
                    "loss": float(ml.detach()),
                    "grad": float(model.shared[0].weight.grad.norm()),
                    "delta": float((model.shared[0].weight.detach() - before).norm()),
                }
            )
            assert min(reports[-1].values()) > 0
    return model.eval(), reports
