"""Extend the archived B1 step with live review and suffix-only feedback distillation."""

import json
import math
from pathlib import Path
from unittest.mock import patch

import live
import original as ref
import torch


def train(model, tok, rows, params, parent, out, arm, smoke):
    torch.use_deterministic_algorithms(True)
    assert torch.are_deterministic_algorithms_enabled()
    cfg = json.loads(Path("bind.json").read_text("utf8"))
    method = cfg["method"]
    assert arm == "joint" and method in live.METHODS
    assert not any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules())
    rows = [dict(x) for x in rows]
    orig_sample = ref.bridge.sample
    pending = []
    cursor = 0

    def sampled(net, tokenizer, prompts, limit, fixed):
        nonlocal pending, cursor
        assert net is model and tokenizer is tok and limit == live.LIMIT and not fixed
        offset = (stats["number"] - 1) * 4
        batch = rows[offset : offset + 4]
        assert prompts == [ref.op.ids(tok, r["public"]) for r in batch]
        drafts = orig_sample(net, tok, prompts, limit, fixed)
        sequences, pending = live.intervene(model, tok, batch, drafts, method, offset)
        cursor = 0
        for r, info in zip(batch, pending, strict=True):
            if info["note"]:
                r["teacher"] = live.private(r["teacher"], info["note"])
            assert ref.op.ids(tok, r["teacher"]) == info["teacher"]
            ref.append(out / "feedback.jsonl", info)
        return sequences

    orig_ce = ref.losses
    orig_step = ref.step
    phase = None
    stats = {}
    groups = {}

    def ce(*args):
        nonlocal phase
        phase = "ce"
        return orig_ce(*args)

    def objective(y, t, kind):
        nonlocal phase, cursor
        phase = "kd"
        assert kind == "forward" and y.requires_grad and not t.requires_grad
        info = pending[cursor]
        cursor += 1
        cut = info["cut"]
        assert 0 <= cut < len(y) <= live.LIMIT and y.shape == t.shape
        assert len(y) - cut == info["supervised"]
        loss = live.suffix_loss(ref.op.divergence, y, t, cut)
        if stats["number"] == 1 or cut > 0:
            live.check_grad(y, t, cut, stats)
        return loss

    def observe(i, g):
        assert phase in groups
        groups[phase][i].add_(g.detach())

    def step(model, tok, batch, arm, opt, params, out, number):
        nonlocal stats, groups
        assert len(batch) == 4 and len(opt.param_groups) == 1
        og = opt.param_groups[0]
        assert og["lr"] == 5e-5 and og["weight_decay"] == 0
        assert list(map(id, og["params"])) == list(map(id, params))
        assert {id(q) for q in params} == {
            id(q)
            for n, q in model.named_parameters()
            if ".default." in n and ".lora_" in n
        }
        stats = {
            "number": number,
            "method": method,
            "lr": og["lr"],
            "seed": 42 + 4 * (number - 1),
            "batch": len(batch),
            "checks": [],
            "suffix_checks": [],
            "deterministic": torch.are_deterministic_algorithms_enabled(),
        }
        groups = {
            k: [torch.zeros_like(p, dtype=torch.float32) for p in params]
            for k in ("ce", "kd")
        }
        hooks = [
            p.register_hook(lambda g, i=i: observe(i, g)) for i, p in enumerate(params)
        ]
        before = [p.detach().clone() for p in params]
        try:
            orig_step(model, tok, batch, arm, opt, params, out, number)
            assert cursor == len(pending) == 4
        finally:
            for h in hooks:
                h.remove()
        with torch.no_grad():

            def dot(a, b):
                return (
                    torch.stack(
                        [
                            torch.dot(x.flatten(), y.flatten())
                            for x, y in zip(a, b, strict=True)
                        ]
                    )
                    .sum()
                    .item()
                )

            a = groups["ce"]
            b = groups["kd"]
            u = math.sqrt(dot(a, a))
            v = math.sqrt(dot(b, b))
            d = dot(a, b)
            w = math.sqrt(sum(t for t in [u * u, v * v, 2 * d]))
            ch = math.sqrt(
                torch.stack(
                    [
                        (p - p0).float().square().sum()
                        for p, p0 in zip(params, before, strict=True)
                    ]
                )
                .sum()
                .item()
            )
            assert u > 0 and v > 0 and w > 0 and ch > 0
            assert number != 1 or len(stats["checks"]) == 4
            assert all(int(opt.state[p]["step"].item()) == number for p in params)
            assert all(
                p.grad is None
                for n, p in model.named_parameters()
                if ".default." not in n
            )
            stats.update(
                ce_norm=u,
                kd_norm=v,
                cosine=d / (u * v),
                joint_norm=w,
                student_change=ch,
                step=number,
                student_tensors=len(params),
                teacher_gradients=0,
            )
            ref.append(out / "supervision.jsonl", stats)
        groups = {}

    with (
        patch.object(ref.bridge, "sample", sampled),
        patch.object(ref, "losses", ce),
        patch.object(ref.bridge, "loss_fn", objective),
        patch.object(ref, "step", step),
    ):
        return ref.train(model, tok, rows, params, parent, out, arm, smoke)
