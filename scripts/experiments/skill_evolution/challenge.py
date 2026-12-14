"""Policy-conditioned practice. Each current model chooses one of two causal interventions per pair."""

import random
from copy import deepcopy
from pathlib import Path

import run as r
import torch
import torch.nn.functional as F
from cases import rows
from learn import delta, read
from program import execute


def family(a, swap_outcome=False):
    x, y, n, old, rev, flip = a

    def change(z, op):
        w = deepcopy(z)
        w["id"] += "_" + op
        hist = w["history"]
        if op == "rotate":
            w["history"] = hist[3:] + hist[:3]
        elif op == "clock":
            i, j = [i for i, h in enumerate(hist) if h[1] == w["k"]]
            col = 2 if swap_outcome else 0
            hist[i][col], hist[j][col] = hist[j][col], hist[i][col]
            w["g"] = 1 - z["g"]
        elif op == "invert":
            for h in hist:
                h[2] = 1 - h[2]
        return w

    # Three pairs test matching, abstention and recency. Their alternatives do not add students.
    return [
        x,
        y,
        n,
        flip,
        old,
        rev,
        change(old, "clock"),
        change(rev, "clock"),
        change(n, "invert"),
        change(n, "rotate"),
        change(old, "rotate"),
        change(rev, "rotate"),
    ]


def pick(probs, target, mode):
    err = 1 - probs[range(12), target]
    chosen = []
    for i in (0, 2, 4):
        j = i + 6
        if mode == "adaptive":
            swap = err[j : j + 2].sum() > err[i : i + 2].sum()
        elif mode == "fixed":
            swap = False
        elif mode == "random":
            swap = False  # overridden by caller
        else:
            raise ValueError(mode)
        p = j if swap else i
        chosen.extend([p, p + 1])
    return chosen


def fit(parent, mode, seed, i, skill, smoke=False):
    name = f"{mode}{seed}_r{i}"
    r.restore(parent)
    xs = rows("learn" + str(i))
    if smoke:
        xs = xs[:6]
    groups = [family(xs[j : j + 6], mode == "outcome") for j in range(0, len(xs), 6)]
    rng = random.Random(seed + i)
    rng.shuffle(groups)
    params = [p for p in r.net.parameters() if p.requires_grad]
    assert len(params) == 392
    opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=0)
    steps = []
    with torch.no_grad():
        anchor = [r.ids(x) for x in groups[0][:6]]
        old = r.logits(anchor)
    for group in groups:
        ps = [r.ids(x) for x in group]
        labels = [execute(x, skill)[0] for x in group]
        # Audit only, never replace a label after seeing an outcome.
        assert labels == [x["g"] for x in group]
        with torch.no_grad():
            r.net.eval()
            prob = r.logits(ps).softmax(-1)
            chosen = pick(prob, labels, "random" if mode == "outcome" else mode)
            if mode in ("random", "outcome"):
                for j in (0, 2, 4):
                    if rng.random() < 0.5:
                        chosen[j : j + 2] = [j + 6, j + 7]
        r.net.train()
        opt.zero_grad(set_to_none=True)
        z = r.logits([ps[k] for k in chosen])
        z.retain_grad()
        t = torch.tensor([labels[k] for k in chosen], device="cuda")
        loss = F.cross_entropy(z, t)
        loss.backward()
        direct = (z.detach().softmax(1) - F.one_hot(t, 3).float()) / 6
        assert torch.allclose(z.grad, direct, atol=1e-6)
        g = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True).item()
        assert g > 0
        opt.step()
        steps.append(
            {
                "uid": group[0]["uid"],
                "ids": [x["id"] for x in group],
                "labels": labels,
                "ps": ps,
                "prob": prob.tolist(),
                "chosen": chosen,
                "loss": loss.item(),
                "grad": g,
                "direct": z.grad.tolist(),
                "student": z.detach().tolist(),
                "lr": opt.param_groups[0]["lr"],
            }
        )
        if len(steps) % 12 == 0:
            print(name, len(steps), loss.item(), flush=True)
    r.net.eval()
    out = Path(name)
    r.net.save_pretrained(out, safe_serialization=True, save_embedding_layers=False)
    path = out / "adapter_model.safetensors"
    gap = delta(parent, path)
    with torch.no_grad():
        new = r.logits(anchor)
        assert not torch.equal(new, old)
        r.restore(parent)
        assert torch.equal(old, r.logits(anchor))
        r.restore(path)
        assert torch.equal(new, r.logits(anchor))
    r.save(
        name + "_trace",
        {
            "program": skill,
            "steps": steps,
            "parent": r.sha(parent),
            "child": r.sha(path),
            "effective": gap,
            "old": old.tolist(),
            "new": new.tolist(),
            "reloaded": True,
            "parent_same": True,
        },
    )
    return path


if __name__ == "__main__":
    r.init()
    p = read("../probe02/skill.json")["program"]
    if __import__("sys").argv[1] == "smoke":
        for arm in ("adaptive", "fixed", "random"):
            fit(r.start, arm, 42, 1, p, True)
            r.evaluate(rows("source1")[:6], arm + "_readout")
