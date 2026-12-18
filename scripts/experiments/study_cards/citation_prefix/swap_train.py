"""Matched-compute two-view citation supervision. Based on the fixed snapshot run."""

import argparse
from pathlib import Path
import torch
from ..plan_a import train as tr, warm
from ..plan_a.train import op, bridge, check, data, append
from ..grounded_opd import panel
from . import branch


from .run import protected_choices
from . import swap_core
from ..grounded_opd import align


def step(model, tok, rows, arm, opt, params, out, number, *, replay=None):
    check(arm in ("repeat", "swap"), "arm")
    digit_ids = branch.digits(lambda txt: tok.encode(txt, add_special_tokens=False))
    opt.zero_grad(set_to_none=True)
    ps = [op.ids(tok, x["public"]) for x in rows]
    ss = bridge.sample(model, tok, ps, 192, False) if replay is None else replay
    if replay is not None:
        check(next(model.parameters()).device.type == "cpu", "offline test only")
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
        ce = (
            0.5
            * torch.nn.functional.cross_entropy(
                z.float(), torch.tensor(gold, device=z.device), reduction="none"
            ).mean()
        )
        (ce / len(rows)).backward()
        cg = z.grad.float().norm(dim=-1).tolist()
        check(
            max(cg) > 0 and torch.isfinite(z.grad).all(),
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
        kl = bridge.loss_fn(y, ref, "forward")
        options = protected_choices(x["choices"], x["good"])
        slot = branch.locate(s, tok.decode, digit_ids, options)
        second = indices = other = None
        if slot:
            alternate, indices = swap_core.swap(x["public"], options, slot, digit_ids)
            control = op.ids(tok, alternate)
            check(len(control) == len(p) and control != p, "view length")
            other = control if arm == "swap" else p
            # Align kernel shapes with the original rollout. The causal row at k
            # cannot see any of the right-side placeholders.
            k = slot["k"]
            padded = s[:k] + [tok.eos_token_id] * (len(s)-k)
            second = op.logits(model, other, padded)[k]
            if number == 1:
                with torch.no_grad():
                    cross = op.logits(model, other, s)[k]
                    check(torch.equal(second, cross), "causal alignment")
                    del cross
        online, aux = swap_core.backward(y, ref, kl, slot, arm, len(rows), second, indices)
        del second
        weight = 0.49 if slot else 0.5
        kg = y.grad.float().norm(dim=-1)
        check(torch.isfinite(kg).all() and kg.max() > 0, "online gradient")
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
                online_gradient=kg.tolist(),
                decision=aux,
                second_prompt=other,
                ce=cev,
                kl=kl.item(),
                weight=weight,
                loss=cev + online,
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
        dict(
            batch=number,
            active_groups=len(rows),
            tokens=sum(map(len, ss)),
            updated=True,
            grad=norm,
            logit_delta=delta,
            direct_grad=direct,
            base_equal=True,
        ),
    )


def run(args):
    from transformers import AutoTokenizer
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak

    gold, dev = tr.load(args.inputs, "sft420")
    notes, dev2 = tr.load(args.inputs, "neutral420")
    check(dev == dev2, "dev")
    rows = [panel.make(a, b) for a, b in zip(gold, notes, strict=True)]
    check(len(rows) == 420 and sum(bool(r["spans"]) for r in rows) == 202, "panel")
    labels = args.inputs.parent / "choices.jsonl"
    for row, target in zip(rows, data.read_jsonl(labels), strict=True):
        check(row["id"] == target["id"], "choice alignment")
        options = target["choices"]
        for q, yes in options.items():
            check(
                q in row["visible"]
                and yes in (0, 1)
                and bool(yes) == (q in row["good"]),
                "invisible choice",
            )
        row.update(choices=options)
    check(sum(set(x["choices"].values()) == {0, 1} for x in rows) == 297, "mixed count")
    check(
        sum(set(protected_choices(x["choices"], x["good"]).values()) == {0, 1}
            for x in rows) == 291, "protected mixed count"
    )
    cfg = dict(
        choices=data.digest(labels),
        local_module=data.digest(Path(branch.__file__)),
        local_weight=0.01,
        per_view=.005,
        core=data.digest(Path(swap_core.__file__)),
        align=data.digest(Path(align.__file__)),
        guard=data.digest(Path(__file__).with_name("run.py")),
        arm=args.arm,
        seed=42,
        init_seed=42,
        lr=5e-5,
        batch=4,
        pin=tr.MATCHED_PIN,
        base="a09a35458c702b33eeacc393d103063234e8bc28",
        parent=warm.validate(args.parent),
        entry=data.digest(Path(__file__)),
        warm_entry=data.digest(Path(warm.__file__)),
        panel=data.digest(Path(panel.__file__)),
        prior=data.digest(Path(tr.__file__)),
        code={
            Path(m.__file__).name: data.digest(Path(m.__file__))
            for m in (bridge, op, op.baseline)
        },
        rollout=192,
        temperature=0.8,
        top_p=0.95,
        weights=[3, 1],
        first=8,
        ce=0.5,
    )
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
        dict(
            updates=len(rows) // 4,
            reload=True,
            norms=norms,
            responses=len(pred),
            empty=sum(not r["content"].strip() for r in pred),
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("model", "parent", "inputs", "pin", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--previous", type=Path)
    ap.add_argument("--mode", choices=["smoke", "formal"], required=True)
    ap.add_argument("--arm", choices=["repeat", "swap"], required=True)
    run(ap.parse_args())
