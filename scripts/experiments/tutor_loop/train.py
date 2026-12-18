"""Skill induction, paired admission, replicated parent, online distillation and inheritance."""

from pathlib import Path
import json, sys, time, random
import numpy as np
import torch
from peft import set_peft_model_state_dict
from . import task as t, engine as e
from scripts.experiments.study_cards import bridge_opd as bridge
from scripts.experiments.study_cards.plan_a import warm
from scripts.experiments.study_cards.content_opsd import logits


def weightpath(p):
    return p / "adapter_model.safetensors"


def restore(p, teacher=False):
    state = warm.weights(p)
    for a in ["snapshot", "default"] if teacher else ["default"]:
        ck = set_peft_model_state_dict(e.net, state, adapter_name=a)
        assert not ck.unexpected_keys and not any(
            "." + a + "." in k and "lora_" in k for k in ck.missing_keys
        )
    e.net.set_adapter("default")
    e.net.eval()


def audit(p, initial):
    src = warm.weights(p)
    diff = []
    assert e.net.active_adapter == "default"
    for n, x in e.net.named_parameters():
        assert x.requires_grad == (".default." in n and ".lora_" in n)
        if not x.requires_grad:
            assert x.grad is None
    for n, m in e.net.named_modules():
        if not hasattr(m, "lora_A") or "default" not in m.lora_A:
            continue
        assert m.scaling["default"] == m.scaling["snapshot"] == 2
        mats = []
        for key in ("lora_A", "lora_B"):
            a, b = getattr(m, key)["default"].weight, getattr(m, key)["snapshot"].weight
            assert a.data_ptr() != b.data_ptr() and torch.equal(
                b.cpu(), src.pop(n + "." + key + ".weight")
            )
            if initial:
                assert torch.equal(a, b)
            mats.extend((a.detach().cpu(), b.cpu()))
        if not initial:
            a, a0, b, b0 = mats
            diff.append(warm.change(a, b, a0, b0, 2))
    assert not src and (
        initial or (len(diff) == 196 and min(diff) > 0 and np.isfinite(diff).all())
    )
    return diff


def fit(tag, parent, examples, rule, arm, seed=42, demonstrations=None):
    assert arm in ("skill", "plain", "sft") and len(examples) % 4 == 0
    if demonstrations is not None:
        assert len(demonstrations) == len(examples) and arm == "sft"
    torch.manual_seed(seed)
    restore(parent, True)
    audit(parent, True)
    folder = e.out / tag
    folder.mkdir()
    pars = [x for x in e.net.parameters() if x.requires_grad]
    lr = 5.0e-5
    opt = torch.optim.AdamW(pars, lr=lr, weight_decay=0.0)
    first = None
    trace = []
    steps = []
    for start in range(0, len(examples), 4):
        batch = examples[start : start + 4]
        ps = [e.ids(t.public(x)) for x in batch]
        if demonstrations is not None:
            seqs = demonstrations[start : start + 4]
        elif arm == "sft":
            seqs = [
                e.tok.encode(
                    t.opening(next(iter(t.truth(x)), None)), add_special_tokens=False
                )
                for x in batch
            ]
        else:
            seqs = bridge.sample(e.net, e.tok, ps, 24, False)
        e.net.train()
        opt.zero_grad(set_to_none=True)
        for i, (x, p, s) in enumerate(zip(batch, ps, seqs, strict=True)):
            assert s and len(s) <= 24 and p == e.ids(t.public(x))
            tp = None
            if arm != "sft":
                tp = e.ids(t.teach(x, rule if arm == "skill" else {"mode": "generic"}))
                assert tp != p
                e.net.eval()
                target = warm.reference(e.net, tp, s)
                e.net.train()
                assert not target.requires_grad
            z = logits(e.net, p, s)
            assert z.requires_grad and len(z) == len(s)
            if arm == "sft":
                loss = torch.nn.functional.cross_entropy(
                    z.float(), torch.tensor(s, device=z.device)
                )
            else:
                loss = bridge.loss_fn(z, target, "forward")
            if first is None:
                z.retain_grad()
                with torch.no_grad():
                    v = logits(e.net, p, s[:1])
                    assert torch.allclose(
                        v.float().log_softmax(-1),
                        z[:1].float().log_softmax(-1),
                        atol=1.0,
                    )
                first = (p, s, z.detach().cpu())
            (loss / 4).backward()
            if not trace:
                g = z.grad.float().norm(dim=-1).tolist()
                assert max(g) > 0 and np.isfinite(g).all()
            trace.append(
                dict(
                    uid=x["uid"],
                    view=x["view"],
                    p=p,
                    teacher=tp,
                    tokens=s,
                    loss=loss.item(),
                    text=e.tok.decode(s),
                )
            )
            del loss, z
        norm = torch.nn.utils.clip_grad_norm_(pars, 1.0, error_if_nonfinite=True).item()
        assert norm > 0 and opt.param_groups[0]["lr"] == lr
        opt.step()
        steps.append(
            dict(index=len(steps) + 1, norm=norm, tokens=sum(map(len, seqs)), lr=lr)
        )
        if len(steps) % 6 == 0:
            print(tag, len(steps), time.ctime(), flush=True)
    e.net.eval()
    diff = audit(parent, False)
    p, s, old = first
    with torch.no_grad():
        new = logits(e.net, p, s).cpu()
    assert not torch.equal(new, old)
    e.net.save_pretrained(
        folder, selected_adapters=["default"], safe_serialization=True
    )
    restore(folder)
    with torch.no_grad():
        assert torch.equal(new, logits(e.net, p, s).cpu())
    e.save(tag + "_roll", trace)
    e.save(
        tag + "_audit",
        dict(
            arm=arm,
            seed=seed,
            parent=e.sha(weightpath(parent)),
            student=e.sha(weightpath(folder)),
            teacher_equal=True,
            diff=diff,
            grad=g,
            steps=steps,
            reload=True,
            shift="prompt+response[:-1], last len(response)",
            tokens=sum(k["tokens"] for k in steps),
        ),
    )
    print(tag, "verified", len(steps), sum(diff), flush=True)
    return folder


def smoke():
    xs = list(t.views(e.pool("source1")[4:6], False))
    rule = dict(
        mode="both",
        lesson="同知识点的另一题也要答对才能回顾。否则直接读本题，不说学生以前做过。",
    )
    e.report(xs, "before")
    e.report(xs, "teacher", rule)
    for arm in ["skill", "plain", "sft"]:
        fit(arm, e.start, xs, rule, arm)
        e.report(xs, "after_" + arm)
    e.save("receipt", dict(updates=3, verified=True))


if __name__ == "__main__":
    e.init(sys.argv[1])
    if sys.argv[2].startswith("smoke"):
        smoke()
    else:
        from .loop import cycle

        cycle()
