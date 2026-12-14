"""Exact three-action policy distillation. No text token loss."""

import json
import random
import sys
from pathlib import Path

import run as r
import torch
import torch.nn.functional as F
from cases import rows
from safetensors.torch import load_file


def delta(path1, path2):
    x, y = load_file(str(path1)), load_file(str(path2))
    assert set(x) == set(y)
    sq = []
    for k in x:
        if "lora_A" not in k:
            continue
        kb = k.replace("lora_A", "lora_B")
        a = torch.cat([y[k], x[k]]).double()
        b = torch.cat([y[kb], -x[kb]], dim=1).double()
        sq.append(max(0.0, 4 * ((b.T @ b) * (a @ a.T)).sum().item()))
    assert len(sq) == 196 and min(sq) > 0
    return sum(sq) ** 0.5


def read(path):
    return json.loads(Path(path).read_text())


def train(parent, mode, seed, round_id, skill, smoke=False):
    name = f"{mode}{seed}_r{round_id}"
    xs = rows("learn" + str(round_id))
    if smoke:
        xs = xs[:6]
    r.restore(parent)
    base_mode = mode.removesuffix("Balanced")
    if mode != base_mode and base_mode not in ("sft", "uniform", "repair"):
        raise ValueError(mode)
    teacher = {
        "evolve": skill["method"],
        "static": "extract",
        "raw": "generic",
        "manual": "manual",
        "words": "plain",
        "sft": "bare",
        "frozen": skill["method"],
        "uniform": skill["method"],
        "repair": skill["method"],
    }[base_mode]
    tp = [r.ids(x, teacher, skill) for x in xs]
    ps = [r.ids(x) for x in xs]
    assert all(r.ids(dict(x, g=-1)) == p for p, x in zip(ps, xs))
    with torch.no_grad():
        # Snapshot the parent on the whole update set before the first gradient.
        z = torch.cat([r.logits(tp[i : i + 12]) for i in range(0, len(xs), 12)])
        old = r.logits(ps[:6])
        repeat = r.logits(tp[:6])
    gold = torch.tensor([x["g"] for x in xs], device="cuda")
    targets = F.one_hot(gold, 3).float() if mode == "sft" else z.softmax(1)
    if base_mode == "repair" or mode.endswith("Balanced"):
        from program import execute
        from verified_targets import targets_for

        if (
            list(skill["program"]) != [True, "latest", 2]
            or skill["method"] != "compact"
        ):
            raise ValueError(
                "This intervention requires the validated latest-match program"
            )
        assert [execute(x, skill["program"])[0] for x in xs] == gold.tolist()
        targets = targets_for(z, gold, mode)
    r.save(
        name + "_targets",
        [
            {
                "id": x["id"],
                "g": x["g"],
                "priv": t,
                "public": p,
                "teacher": l,
                "target": a,
            }
            for x, t, p, l, a in zip(
                xs, tp, ps, z.tolist(), targets.tolist(), strict=True
            )
        ],
    )
    print(name, "teacher", int((targets.argmax(1) == gold).sum()), len(xs), flush=True)
    params = [p for p in r.net.parameters() if p.requires_grad]
    assert len(params) == 392
    opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=0)
    steps = []
    rng = random.Random(seed + round_id)
    order = list(range(len(xs) // 6))
    rng.shuffle(order)
    r.net.train()
    for i in order:
        lo = i * 6
        s = slice(lo, lo + 6)
        student = r.logits(ps[s])
        student.retain_grad()
        target = targets[s]
        kl = F.kl_div(student.log_softmax(1), target, reduction="none").sum(1)
        # Risk weighting of the student's current errors within this matched family.
        w = (
            (kl.detach().clamp(max=4) * 0.65).softmax(0)
            if mode in ("evolve", "frozen")
            else torch.full_like(kl, 1 / 6)
        )
        if mode.endswith("Balanced"):
            from verified_targets import weights_for

            w = weights_for(gold[s], mode, kl)
        loss = (w * kl).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        expected = (student.detach().softmax(1) - target) * w[:, None]
        assert torch.allclose(student.grad, expected, atol=1.0e-6)
        g = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True).item()
        assert g > 0
        opt.step()
        steps.append(
            {
                "uid": xs[lo]["uid"],
                "loss": loss.item(),
                "grad": g,
                "direct": student.grad.tolist(),
                "student": student.detach().tolist(),
                "weights": w.tolist(),
                "lr": opt.param_groups[0]["lr"],
            }
        )
        if len(steps) % 12 == 0:
            print(name, "step", len(steps), loss.item(), flush=True)
    r.net.eval()
    out = Path(name)
    r.net.save_pretrained(out, safe_serialization=True, save_embedding_layers=False)
    path = out / "adapter_model.safetensors"
    gap = delta(parent, path)
    with torch.no_grad():
        new = r.logits(ps[:6])
        assert not torch.equal(old, new)
        r.restore(parent)
        assert torch.equal(repeat, r.logits(tp[:6]))
        r.restore(path)
        assert torch.equal(new, r.logits(ps[:6]))
    r.save(
        name + "_steps",
        {
            "steps": steps,
            "parent": r.sha(parent),
            "child": r.sha(path),
            "effective": gap,
            "old": old.tolist(),
            "new": new.tolist(),
            "teacher": repeat.tolist(),
            "reloaded": True,
            "teacher_same": True,
        },
    )
    return path


def smoke():
    assert read("../probe02/admission.json")["passed"]
    sk = read("../probe02/skill.json")
    sk["method"] = read("../probe02/admission.json")["method"]
    for mode in ["evolve", "sft", "static", "raw", "uniform"]:
        train(r.start, mode, 42, 1, sk, True)
        r.evaluate(rows("source1")[:6], mode + "_readout")


if __name__ == "__main__":
    r.init()
    if sys.argv[1] == "smoke":
        smoke()
