"""Two-view CE with a common, public on-policy trajectory and fixed teacher."""

import argparse
from pathlib import Path

import torch

from ..plan_a import train as tr
from ..plan_a import warm
from ..plan_a.train import append, bridge, check, data, op
from . import align, panel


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
        # Two equal forward/backward passes in both conditions. No label shift
        # here: op.logits already reads logits starting at len(prompt) - 1.
        other = op.ids(tok, align.reverse(x["public"])) if arm == "paired" else p
        check(len(other) + len(gold) <= 32768 and all(keep), "view")
        views = []
        for prompt in (p, other):
            model.train()
            z = op.logits(model, prompt, gold)
            z.retain_grad()
            loss = (
                torch.nn.functional.cross_entropy(
                    z.float(), torch.tensor(gold, device=z.device)
                )
                * 0.25
            )
            (loss / len(rows)).backward()
            grad = z.grad.float().norm(dim=-1)
            check(torch.isfinite(grad).all() and grad.max() > 0, "CE")
            views.append((loss.item(), grad.tolist()))
            del z, loss, grad
        cev, weight = sum(v[0] for v in views), 0.5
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
        kl = bridge.loss_fn(y, ref, "forward")
        (kl * (weight / len(rows))).backward()
        kg = y.grad.float().norm(dim=-1)
        check(torch.isfinite(kg).all() and kg.max() > 0, "online gradient")
        if i == 0:
            anchor = (t, p, s, ref.cpu(), y.detach().cpu(), kg.tolist())
        append(
            out / "rollouts.jsonl",
            {
                "id": x["id"],
                "prompt": p,
                "teacher": t,
                "tokens": s,
                "candidate": 0,
                "response": tok.decode(s),
                "gold": gold,
                "keep": keep,
                "ce_gradient": views[0][1],
                "second_prompt": other,
                "second_gradient": views[1][1],
                "ce_terms": [v[0] for v in views],
                "kl_gradient": kg.tolist(),
                "ce": cev,
                "kl": kl.item(),
                "weight": weight,
                "loss": cev + weight * kl.item(),
            },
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
    rows = [align.make(a, b, args.arm) for a, b in zip(gold, notes, strict=True)]
    check(
        len(rows) == 420 and sum(bool(r.get("removed")) for r in rows) == 202, "panel"
    )
    cfg = {
        "arm": args.arm,
        "seed": 42,
        "init_seed": 42,
        "lr": 5e-5,
        "batch": 4,
        "pin": tr.MATCHED_PIN,
        "base": "a09a35458c702b33eeacc393d103063234e8bc28",
        "parent": warm.validate(args.parent),
        "entry": data.digest(Path(__file__)),
        "warm_entry": data.digest(Path(warm.__file__)),
        "align": data.digest(Path(align.__file__)),
        "panel": data.digest(Path(panel.__file__)),
        "prior": data.digest(Path(tr.__file__)),
        "code": {
            Path(m.__file__).name: data.digest(Path(m.__file__))
            for m in (bridge, op, op.baseline)
        },
        "rollout": 192,
        "temperature": 0.8,
        "top_p": 0.95,
        "weights": [3, 1],
        "first": 8,
        "ce": 0.5,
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
        step(model, tok, rows[i : i + 4], args.arm, opt, params, out, i // 4 + 1)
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
    ap.add_argument("--arm", choices=["repair", "paired"], required=True)
    run(ap.parse_args())
