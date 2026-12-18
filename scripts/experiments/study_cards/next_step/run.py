"""Add a masked-prompt mathematical continuation to the uniform demonstration run."""

import argparse
from pathlib import Path

import torch

from ..grounded_opd import panel
from ..plan_a import train as tr
from ..plan_a import warm
from ..plan_a.train import append, bridge, check, data, op


def supervised(z, gold, coefficient, batch):
    check(z.requires_grad and z.shape[0] == len(gold) > 0, "action alignment")
    y = torch.tensor(gold, device=z.device)
    z.retain_grad()
    ce = (
        coefficient
        * torch.nn.functional.cross_entropy(z.float(), y, reduction="none").mean()
    )
    (ce / batch).backward()
    with torch.no_grad():
        grad = z.grad.float()
        norms = grad.norm(dim=-1)
        expected = (z.float().softmax(-1).gather(1, y[:, None]).flatten() - 1) * (
            coefficient / (batch * len(gold))
        )
        observed = grad.gather(1, y[:, None]).flatten()
        deviation = (expected - observed).abs().max().item()
        check(
            torch.isfinite(norms).all()
            and norms.max() > 0
            and deviation < 0.006 * coefficient / (batch * len(gold)),
            "CE derivative",
        )
    return ce.item(), norms.tolist(), deviation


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
        active = bool(x["action"])
        weight = 0.5
        raw, cg, err = supervised(
            op.logits(model, p, gold), gold, 0.25 if active else 0.5, len(rows)
        )
        extra, ag, ae, lead, action = 0.0, [], 0.0, [], []
        if active:
            lead = tok.encode(x["prefix"], add_special_tokens=False)
            action = tok.encode(x["action"], add_special_tokens=False) + [
                tok.eos_token_id
            ]
            check(
                len(p) + len(lead) + len(action) <= 32768
                and lead + action[:-1]
                == tok.encode(x["prefix"] + x["action"], add_special_tokens=False),
                "action boundary",
            )
            extra, ag, ae = supervised(
                op.logits(model, p + lead, action), action, 0.25, len(rows)
            )
        cev = raw + extra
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
                "ce_gradient": cg,
                "kl_gradient": kg.tolist(),
                "ce": cev,
                "original_ce": raw,
                "action_ce": extra,
                "action": action,
                "lead": lead,
                "action_gradient": ag,
                "action_error": ae,
                "original_error": err,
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
    rows = [panel.make(a, b) for a, b in zip(gold, notes, strict=True)]
    check(len(rows) == 420 and sum(bool(r["spans"]) for r in rows) == 202, "panel")
    extra = args.inputs.parent / "actions.jsonl"
    for r, a in zip(rows, data.read_jsonl(extra), strict=True):
        check(
            set(a) == {"id", "action", "prefix"} and a["id"] == r["id"],
            "auxiliary binding",
        )
        r.update(a)
    check(sum(bool(r["action"]) for r in rows) == 268, "active")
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
        "aux_ce": 0.25,
        "actions": data.digest(extra),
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
    ap.add_argument("--arm", choices=["math"], required=True)
    run(ap.parse_args())
