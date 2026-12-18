"""Counterexample replay. Equal exposures per source operation. No teacher logits or external judge."""

import sys, time, random, json, math
from pathlib import Path
import torch
import numpy as np
from scripts.experiments.tutor_loop import engine as e
from scripts.experiments.tutor_loop.train import restore, audit, weightpath
from .task import OPS, contrast


def draw(rows, seed):
    # One challenger per problem per round, drawn independently of scores.
    r = random.Random(seed)
    return [(x, r.choice(x["alts"])) for x in rows]


def four(pairs):
    return [v for x, w in pairs for v in contrast(x, w)]


def pick(pairs, logits, method, n, seed):
    # Freeze within-operation budgets. Prefer recoverable confusion pairs and keep some anchors.
    r = random.Random(seed + 197)
    chosen = []
    for o in OPS:
        idx = [i for i, (x, _) in enumerate(pairs) if x["op"] == o]
        r.shuffle(idx)
        if method != "uniform":

            def score(i):
                z = logits[i] * np.array([1, 1, -1, -1])
                # Each error corrected by removing the conflicting result is itself a teaching witness.
                broken = (z <= 0).sum()
                discord = int((z[0] > 0) != (z[1] > 0)) + int((z[2] > 0) != (z[3] > 0))
                return (discord, int(0 < broken < 4), -np.min(z))

            idx.sort(key=score, reverse=True)
        chosen.extend(idx[:n])
    r.shuffle(chosen)
    assert len(set(chosen)) == 4 * n
    return chosen


def scores(q):
    good = (q > 0) == [True, True, False, False]
    return dict(
        all=int(good.all(1).sum()),
        fields=good.sum(0).tolist(),
        n=len(q),
        flip=int((good[:, ::2] != good[:, 1::2]).sum()),
    )


def update(r, tag, start, rows):
    restore(start, True)
    audit(start, True)
    net = e.net
    pars = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(pars, lr=2e-5, weight_decay=0.0)
    info = []
    tdata = []
    assert len(rows) % 16 == 0
    for k in range(0, len(rows), 16):
        ps = [r.tokens(x) for x in rows[k : k + 16]]
        net.train()
        opt.zero_grad(set_to_none=True)
        z, y, m = r.forward(ps)
        sign = z.new_tensor([1, 1, -1, -1]).repeat(len(ps) // 4)
        loss = torch.nn.functional.softplus(-sign * z).mean()
        z.retain_grad()
        if k == 0:
            first = z.detach().cpu()
            with torch.no_grad():
                ref = r.forward([ps[0]])[0]
                assert abs((ref[0] - z[0]).item()) < 1.5
        loss.backward()
        grad = z.grad.detach()
        assert (
            torch.isfinite(grad).all()
            and (grad * sign <= 0).all()
            and grad.abs().max() > 0
        )
        norm = torch.nn.utils.clip_grad_norm_(pars, 1.0, error_if_nonfinite=True).item()
        assert norm > 0
        opt.step()
        info.append(
            dict(
                step=k // 16 + 1,
                loss=loss.item(),
                lr=opt.param_groups[0]["lr"],
                norm=norm,
                grad=grad.tolist(),
                before=z.detach().tolist(),
            )
        )
        tdata.extend(
            dict(tokens=p, target=int(s))
            for p, s in zip(ps, sign.tolist(), strict=True)
        )
        if len(info) % 8 == 0:
            print(tag, len(info), time.ctime(), flush=True)
    net.eval()
    diff = audit(start, False)
    dest = e.out / tag
    net.save_pretrained(dest, selected_adapters=["default"], safe_serialization=True)
    initial = [x["tokens"] for x in tdata[:16]]
    with torch.no_grad():
        after = r.forward(initial)[0].cpu()
    restore(dest)
    with torch.no_grad():
        assert torch.equal(after, r.forward(initial)[0].cpu())
    assert not torch.equal(first, after)
    e.save(tag + "_tokens", tdata)
    e.save(
        tag + "_update",
        dict(
            steps=info,
            delta=diff,
            parent=e.sha(weightpath(start)),
            student=e.sha(weightpath(dest)),
            after=after.tolist(),
            reference_equal=True,
            reloaded=True,
        ),
    )
    return dest


def smoke(r):
    pairs = draw(e.pool("probe"), 42)
    out = r.evaluate(four(pairs), "probe").reshape(-1, 4)
    selected = pick(pairs, out, "adaptive", 1, 42)
    rows = four([pairs[i] for i in selected])
    e.save("selected", selected)
    dest = update(r, "one", r.parent, rows)
    for blind in [True, False]:
        z = r.evaluate(rows, "short" + str(int(blind)), blind)
        print("short", blind, scores(z.reshape(-1, 4)))
    e.save("receipt", dict(ok=True, sha=e.sha(weightpath(dest))))


def main(r, stage):
    if stage.startswith("smoke"):
        smoke(r)
    else:
        from .cycles import run

        run(r, stage)
