"""Offline worker for cycles.py adaptive. No references, no network grading."""

import json
import math
import os
import sys
from pathlib import Path

import torch

if __package__:
    from ...action_distillation import v3
    from .. import tutor_steps as ts
else:
    import tutor_steps as ts
    import v3


def mixed_target(public, extra, weight):
    """Combine probabilities, not logits. Both predictions share the student prefix."""
    if (
        public.requires_grad
        or extra.requires_grad
        or public.shape != extra.shape
        or type(weight) not in (int, float)
        or not 0 <= weight <= 1
    ):
        raise ValueError("invalid frozen teacher pair or weight")
    if weight == 1:
        return extra
    if weight == 0:
        return public
    return torch.logaddexp(
        public.float().log_softmax(-1) + math.log1p(-weight),
        extra.float().log_softmax(-1) + math.log(weight),
    )


def target(net, p, t, y, weight):
    extra = ts.teacher(net, t, y, "joint", v3)
    if weight == 1:
        return extra
    return mixed_target(ts.teacher(net, p, y, "joint", v3), extra, weight)


def backward(net, p, t, y, ref, scale):
    assert not ref.requires_grad and p != t and y and 0 < scale <= 1
    z = ts.full_logits(net, p, y)
    assert z.shape == ref.shape and len(y) == len(z)
    z.retain_grad()
    loss = v3.action_kl(z, ref)
    assert torch.isfinite(loss) and float(loss.detach()) >= -1e-4
    (loss * scale).backward()
    grad = ts.check_grad(z, ref, scale, True)
    return dict(
        kl=loss.item(), gradient=grad, offsets=[len(p) - 1, len(t) - 1], scale=scale
    ), z.detach()


def run(out, base, adapter):
    import gpu_shared as gs
    import lib
    from free_gpu import assign, greedy

    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    torch.use_deterministic_algorithms(True)
    net, tok, pin, cfg, static = gs.initialize(out, base, adapter, True)
    assert pin["entry"] == "cycles.py adaptive" and cfg["trainable"] == 20185088
    tasks = [json.loads(x) for x in Path("tasks.jsonl").read_text("utf8").splitlines()]
    assert len(tasks) == pin["size"] == len(set(x["idx"] for x in tasks))
    for x in tasks:
        for k, p in x["prompts"].items():
            assert (
                tok.apply_chat_template(
                    p["messages"], tokenize=True, add_generation_prompt=True
                )
                == p["ids"]
            )
            assert len(p["ids"]) + pin["eval_cap"] <= 4096
            if k != "P":
                assert p["messages"][0] == x["prompts"]["P"]["messages"][0]
                assert p["messages"][1]["content"].startswith(
                    x["prompts"]["P"]["messages"][1]["content"] + "\n"
                )
        if "E" in x["prompts"]:
            assert len(x["prompts"]["E"]["ids"]) == len(x["prompts"]["C"]["ids"])
    params = gs.parameters(net, "default")

    def load(w):
        with torch.no_grad():
            assign(net, w, pin["snapshot"], adapter)
        gs.check_model(net, pin["snapshot"], static, True)

    def generate(tag, arm):
        net.eval()
        model = gs.signature(net)
        # Same grouping, order and padding width for every arm, including no-hit controls.
        for start in range(0, len(tasks), pin["eval_batch"]):
            group = tasks[start : start + pin["eval_batch"]]
            prompts = [x["prompts"].get(arm, x["prompts"]["P"]) for x in group]
            width = max(len(p["ids"]) for x in group for p in x["prompts"].values())
            records = [dict(prompts={"active": p}, prefix=[]) for p in prompts]
            replies = greedy(
                net, tok, cfg, records, "active", pin["eval_cap"], width, 1.0
            )
            for x, p, reply in zip(group, prompts, replies, strict=True):
                gs.append(
                    out / "outputs.jsonl",
                    dict(
                        arm=tag, idx=x["idx"], weights=model, prompt=p["ids"], **reply
                    ),
                )
        assert gs.signature(net) == model
        gs.check_model(net, pin["snapshot"], static, True)

    models = {}
    updates = 0
    for arm, spec in pin["jobs"].items():
        load(spec["from"])
        if not spec["train"]:
            generate(arm, spec["read"])
            continue
        initial = {k: v.detach().clone() for k, v in params.items()}
        opt = torch.optim.AdamW(
            list(params.values()),
            lr=pin["lr"],
            weight_decay=0.0,
            foreach=False,
            fused=False,
        )
        if pin["mode"] == "short":
            generate(arm + "before", "P")
        for j, start in enumerate(range(0, len(tasks), pin["batch"]), 1):
            batch = tasks[start : start + pin["batch"]]
            assert len(batch) == pin["batch"]
            opt.zero_grad(set_to_none=True)
            before = gs.signature(net)
            seed = pin["seed"] + j
            ps = [x["prompts"]["P"]["ids"] for x in batch]
            ys = ts.rollout(net, tok, ps, seed, pin["cap"], False)
            assert gs.signature(net) == before
            gs.check_model(net, pin["snapshot"], static, True)
            for i, (x, p, y) in enumerate(zip(batch, ps, ys, strict=True)):
                t = x["prompts"][arm]["ids"]
                assert (
                    y and not set(y[:-1]) & set(cfg["stops"]) and len(y) <= pin["cap"]
                )
                if not i and j == 1:
                    ts.probe_shift(net, p, y)
                    with ts.frozen(net):
                        ts.probe_shift(net, t, y)
                weight = x["mix"][arm] if "mix" in x else 1.0
                assert 0 < weight <= 1
                ref = target(net, p, t, y, weight)
                net.train()
                stats, z = backward(net, p, t, y, ref, 1 / len(batch))
                if not i:
                    anchor = (p, t, y, z.cpu(), ref.cpu(), weight)
                gs.append(
                    out / "rollouts.jsonl",
                    dict(
                        arm=arm,
                        step=j,
                        idx=x["idx"],
                        seed=seed,
                        teacher=pin["snapshot"],
                        student=before,
                        prompt=p,
                        privileged=t,
                        mix_weight=weight,
                        tokens=y,
                        content=tok.decode(y, skip_special_tokens=True),
                        ended=y[-1] in cfg["stops"],
                        **stats,
                    ),
                )
                del z, ref
            assert all(p.grad is not None for p in params.values())
            grads = {k: p.grad.norm().item() for k, p in params.items()}
            norm = torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            ).item()
            assert norm > 0 and opt.param_groups[0]["lr"] == pin["lr"]
            opt.step()
            updates += 1
            assert all(opt.state[p]["step"].item() == j for p in params.values())
            after = gs.signature(net)
            assert after != before
            p, t, y, old, ref, weight = anchor
            assert torch.equal(target(net, p, t, y, weight).cpu(), ref)
            with torch.no_grad():
                net.eval()
                drift = (ts.full_logits(net, p, y).cpu() - old).abs().max().item()
            assert drift > 0 and math.isfinite(drift)
            teacher = gs.check_model(net, pin["snapshot"], static, True)
            gs.append(
                out / "steps.jsonl",
                dict(
                    arm=arm,
                    step=j,
                    teacher=teacher,
                    teacher_drift=0,
                    before=before,
                    after=after,
                    student_drift=drift,
                    norm=norm,
                    grads=grads,
                    lr=pin["lr"],
                ),
            )
            opt.zero_grad(set_to_none=True)
            print(arm, j, norm, drift, flush=True)
        delta = lib.delta(net, initial)
        assert delta["effective_l2"] > 0 and delta["active_products"] == 196
        models[arm] = dict(
            trial=pin["stage"],
            key=arm,
            weights=after,
            files=lib.save_model(net, out, arm, adapter),
            change=delta,
        )
        if pin["mode"] == "short":
            generate(arm + "after", "P")
        del opt, initial
    assert updates == pin["planned_updates"]
    gs.save(
        out / "done.json",
        dict(
            updates=updates,
            models=models,
            api=0,
            teacher=gs.check_model(net, pin["snapshot"], static, True),
            peak=torch.cuda.max_memory_allocated(),
        ),
    )


def main(argv):
    assert __debug__ and not __package__ and len(argv) == 2
    import gpu_shared

    sys.argv = [sys.argv[0], *argv]
    gpu_shared.execute(run)
