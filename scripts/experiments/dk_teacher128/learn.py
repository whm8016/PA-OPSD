"""Full-length online demonstration distillation with optional CE routing."""

import torch

from scripts.experiments.study_cards.plan_a import train as tr
from scripts.experiments.study_cards.plan_a import warm
from scripts.experiments.study_cards.plan_a.train import append, bridge, check, data, op


def losses(ce_logits, targets, keep, arm):
    ce = torch.nn.functional.cross_entropy(ce_logits.float(), targets, reduction="none")
    mask = keep.float() if arm == "route" else torch.ones_like(ce)
    return 0.5 * (ce * mask).mean(), 1 - 0.5 * mask.mean().item()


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
        keep = [1] * len(gold)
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
            arm,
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
        kl = bridge.loss_fn(y, ref, "forward")
        (kl * (weight / len(rows))).backward()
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
                kl_gradient=kg.tolist(),
                ce=cev,
                kl=kl.item(),
                weight=weight,
                loss=cev + weight * kl.item(),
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


def train(model, tok, rows, params, parent, out, arm, smoke):
    assert len(rows) == (4 if smoke else 128)
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0)
    for i in range(0, len(rows), 4):
        batch = rows[i : i + 4]
        torch.manual_seed(42 + i)
        if arm in ("continue", "demo"):
            assert all("teacher" not in x for x in batch)
            assert tr.step(
                model, tok, batch, "sft420", opt, params, out, i // 4 + 1, False
            )
        else:
            assert arm in ("joint", "feedback")
            step(model, tok, batch, "uniform", opt, params, out, i // 4 + 1)
        print(arm, i + 4, i // 4 + 1, flush=True)
    norms = warm.audit(model, parent, initial=False)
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
    return len(rows) // 4, norms
