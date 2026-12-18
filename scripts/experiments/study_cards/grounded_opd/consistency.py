"""Matched public order training with optional citation consistency."""

import argparse
import random
from pathlib import Path

import torch

from ..plan_a import train as tr
from ..plan_a import warm
from ..plan_a.train import append, bridge, check, data, op
from . import order, order_readout, panel
from . import order_augment as aug
from . import run as original
from .run import losses

ARMS = tuple(
    a + str(seed)
    for a in ("sft", "joint", "paired", "consistent")
    for seed in (314, 2718)
)


def js(a, b, positions):
    # Jensen-Shannon divergence on full vocabularies, only where an old ID digit was emitted.
    import math

    u, v = [z[positions].float().log_softmax(-1) for z in (a, b)]
    m = torch.logaddexp(u, v) - math.log(2)
    return (0.5 * ((u.exp() * (u - m)).sum(-1) + (v.exp() * (v - m)).sum(-1))).mean()


def prepare(rows, arm):
    check(arm in ARMS, "unregistered condition")
    seed = int(arm.lstrip("abcdefghijklmnopqrstuvwxyz"))
    random.Random(seed).shuffle(rows)
    rows[:] = [aug.permute(x, seed) for x in rows]
    return seed


def step(model, tok, rows, arm, opt, params, out, number):
    opt.zero_grad(set_to_none=True)
    ps = [op.ids(tok, x["public"]) for x in rows]
    ss = bridge.sample(model, tok, ps, 192, False)
    for i, (x, p, s) in enumerate(zip(rows, ps, ss, strict=True)):
        t = op.ids(tok, x["teacher"])
        encoded = tok(
            x["content"], return_offsets_mapping=True, add_special_tokens=False
        )
        gold = encoded.input_ids + [tok.eos_token_id]
        keep = panel.target_mask(encoded.offset_mapping, x["spans"])
        check(
            len(gold) == len(keep)
            and len(t) + len(s) <= 32768
            and len(p) + len(gold) <= 32768,
            "length",
        )
        model.train()
        z = op.logits(model, p, gold)
        z.retain_grad()
        ce, weight = losses(
            z,
            torch.tensor(gold, device=z.device),
            torch.tensor(keep, device=z.device),
            "uniform",
        )
        (ce / len(rows)).backward()
        cg = z.grad.float().norm(dim=-1).tolist()
        check(
            max(cg) > 0
            and all(v == 0 for v, k in zip(cg, keep) if not k and arm == "route"),
            "CE mask",
        )
        cev = ce.item()
        del z, ce
        ref = tr.frozen(model, t, s)
        model.train()
        y = op.logits(model, p, s)
        check(
            y.requires_grad
            and not ref.requires_grad
            and y.shape == ref.shape
            and len(y) == len(s),
            "KL",
        )
        y.retain_grad()
        left = bridge.loss_fn(y, ref, "forward")
        current = x["public"][1]["content"].splitlines()[1][1:-1]
        positions = aug.digit_positions(tok, s, current)
        two = x["twin"] is not None
        second = op.ids(tok, x["twin"]) if two else None
        penalty = y.new_zeros((), dtype=torch.float32)
        coefficient = 0.08 if arm.startswith("consistent") else 0.0
        js_grad = 0.0
        if two:
            check(len(second) == len(p) and second != p, "order changed length")
            other = op.logits(model, second, s)
            other.retain_grad()
            right = bridge.loss_fn(other, ref, "forward")
            kl = (left + right) * 0.5
            if positions:
                penalty = js(y, other, positions)
                if number == 1 and coefficient:
                    # Measure the direct contribution separately, before adding the KL.
                    grad = torch.autograd.grad(
                        penalty * (coefficient / len(rows)),
                        (y, other),
                        retain_graph=True,
                    )
                    js_grad = [a.float().norm(dim=-1).tolist() for a in grad]
                    check(
                        all(
                            v == 0
                            for vs in js_grad
                            for j, v in enumerate(vs)
                            if j not in positions
                        ),
                        "JS mask",
                    )
                    del grad
                    y.grad = other.grad = None
        else:
            kl = left
        ((kl * weight + coefficient * penalty) / len(rows)).backward()
        kg = y.grad.float().norm(dim=-1)
        check(torch.isfinite(kg).all() and kg.max() > 0, "online gradient")
        extra = {
            "twin": second,
            "edit": x["edit"],
            "positions": positions,
            "js": penalty.item(),
            "js_grad": js_grad,
            "coefficient": coefficient,
            "left": left.item(),
            "right": None,
            "other_gradient": None,
        }
        if two:
            og = other.grad.float().norm(dim=-1)
            check(torch.isfinite(og).all() and og.max() > 0, "twin gradient")
            extra.update(right=right.item(), other_gradient=og.tolist())
            del other, right, og
        del penalty, left
        if i == 0:
            anchor = (t, p, s, ref.cpu(), y.detach().cpu(), kg.tolist())
        append(
            out / "rollouts.jsonl",
            dict(
                id=x["id"],
                prompt=p,
                teacher=t,
                tokens=s,
                candidate=0,
                response=tok.decode(s),
                gold=gold,
                keep=keep,
                ce_gradient=cg,
                kl_gradient=kg.tolist(),
                ce=cev,
                kl=kl.item(),
                weight=weight,
                loss=cev + weight * kl.item() + coefficient * extra["js"],
                **extra,
            ),
        )
        del ref, y, kl, kg
    t, p, s, before, student, direct = anchor
    norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True).item()
    check(norm > 0, "zero gradient")
    opt.step()
    with torch.no_grad():
        check(torch.equal(before, tr.frozen(model, t, s).cpu()), "teacher changed")
        model.train()
        delta = (student.float() - op.logits(model, p, s).cpu().float()).norm().item()
        check(0 < delta < float("inf"), "student failed")
    append(
        out / "steps.jsonl",
        {
            "batch": number,
            "active_groups": len(rows),
            "tokens": sum(map(len, ss)),
            "updated": True,
            "grad": norm,
            "logit_delta": delta,
            "direct_grad": direct,
            "base_equal": True,
        },
    )


def run(args):
    from transformers import AutoTokenizer

    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak

    gold, dev = tr.load(args.inputs, "sft420")
    notes, dev2 = tr.load(args.inputs, "neutral420")
    check(dev == dev2, "dev")
    rows = [panel.make(a, b) for a, b in zip(gold, notes, strict=True)]
    check(len(rows) == 420 and sum(bool(r["spans"]) for r in rows) == 202, "panel")
    seed = prepare(rows, args.arm)
    sft = args.arm.startswith("sft")
    if sft:
        rows = [
            {k: x[k] for k in ("public", "content", "id", "prediction")} for x in rows
        ]
    cfg = {
        "joint": data.digest(Path(original.__file__)),
        "sampling": "none" if sft else "online",
        "aug": data.digest(Path(aug.__file__)),
        "swap": data.digest(Path(order.__file__)),
        "emit": data.digest(Path(order_readout.__file__)),
        "js": 0.08 if args.arm.startswith("consistent") else 0.0,
        "two": args.arm.startswith(("paired", "consistent")),
        "arm": args.arm,
        "seed": seed,
        "init_seed": 42,
        "lr": 5e-5,
        "batch": 4,
        "pin": tr.MATCHED_PIN,
        "base": "a09a35458c702b33eeacc393d103063234e8bc28",
        "parent": warm.validate(args.parent),
        "entry": data.digest(Path(__file__)),
        "warm_entry": data.digest(Path(warm.__file__)),
        "panel": data.digest(Path(panel.__file__)),
        "prior": data.digest(Path(tr.__file__)),
        "code": {
            Path(m.__file__).name: data.digest(Path(m.__file__))
            for m in (bridge, op, op.baseline)
        },
        "rollout": 0 if sft else 192,
        "temperature": 0.8,
        "top_p": 0.95,
        "weights": [3, 1],
        "first": 8,
        "ce": 1.0 if sft else 0.5,
    }
    tr.validate_mode(args, cfg)
    if args.mode == "smoke":
        rows, dev = rows[:4], dev[:4]
    out = args.out
    out.mkdir(exist_ok=False)
    data.write_json(
        out / "config.json",
        dict(
            cfg, mode=args.mode, ids=[x["id"] for x in rows], dev=[x["id"] for x in dev]
        ),
    )
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "device")
    check(
        op.verified_base(args.pin, args.model)["base_revision"] == cfg["base"], "base"
    )
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = op.baseline.new_student(args.model)
    reduce_mlp_peak(model, training_only=True)
    warm.initialize(model, args.parent)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0
    params = [p for p in model.parameters() if p.requires_grad]
    warm.audit(model, args.parent, initial=True)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0)
    for i in range(0, len(rows), 4):
        torch.manual_seed(cfg["seed"] + i)
        batch = rows[i : i + 4]
        if sft:
            tr.step(model, tok, batch, "sft420", opt, params, out, i // 4 + 1, False)
        elif cfg["two"]:
            step(model, tok, batch, args.arm, opt, params, out, i // 4 + 1)
        else:
            original.step(model, tok, batch, "uniform", opt, params, out, i // 4 + 1)
        print(i + 4, i // 4 + 1, flush=True)
    norms = warm.audit(model, args.parent, initial=False)
    model.eval()
    model.save_pretrained(out / "adapter", selected_adapters=["default"])
    with torch.no_grad():
        p = op.ids(tok, rows[0]["public"])
        seq = data.read_jsonl(out / "rollouts.jsonl")[0]["tokens"]
        before = op.logits(model, p, seq)
        model.load_adapter(out / "adapter", adapter_name="test")
        model.set_adapter("test")
        model.eval()
        check(torch.equal(before, op.logits(model, p, seq)), "reload")
    tr.export(model, tok, dev, out, cfg)
    order_readout.emit(
        model, tok, [order.swap(x)[0] for x in dev], out / "swapped.jsonl"
    )
    pred = data.read_jsonl(out / "generate/responses.jsonl")
    check([r["id"] for r in pred] == [r["id"] for r in dev], "coverage")
    data.write_json(
        out / "receipt.json",
        {
            "updates": len(rows) // 4,
            "reload": True,
            "norms": norms,
            "responses": len(pred),
            "empty": sum(not r["content"].strip() for r in pred),
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("model", "parent", "inputs", "pin", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--previous", type=Path)
    ap.add_argument("--mode", choices=["smoke", "formal"], required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    run(ap.parse_args())
