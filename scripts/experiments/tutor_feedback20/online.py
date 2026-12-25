"""Change only the teacher message after a real public rollout in B0's joint loop."""

import math
import os
import hashlib
import random
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

try:
    from .core import add_notice, digest, inspect_claim, placement, routing
    from .probe import critic
except ImportError:
    from core import add_notice, digest, inspect_claim, placement, routing
    from probe import critic


@torch.no_grad()
def init_student(net, warm, parent, cfg):
    if cfg["student"] == "joint42":
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        before = load_file("student.safetensors")
        set_peft_model_state_dict(net, before, adapter_name="default")
        net.set_adapter("default")
        warm.audit(net, parent, initial=False)
    else:
        assert cfg["student"] == "sft420"
        before = warm.weights(parent)
    found = 0
    for k, p in net.named_parameters():
        if ".lora_" in k and ".default." in k:
            assert p.requires_grad and torch.equal(
                p.detach().cpu(), before[k.replace(".default.", ".")]
            )
            found += 1
        else:
            assert not p.requires_grad
    assert found == len(before) == 392
    return before


@torch.no_grad()
def effective_change(net, warm, before):
    # A historical joint42 student must be compared to joint42, not just the 420 teacher.
    result = {}
    for name, m in net.named_modules():
        if not hasattr(m, "lora_A") or "default" not in m.lora_A:
            continue
        mats = []
        for key in ("lora_A", "lora_B"):
            saved = before[f"{name}.{key}.weight"]
            mats.append((getattr(m, key)["default"].weight.cpu(), saved))
        (a, a0), (b, b0) = mats
        delta = warm.change(a, b, a0, b0, m.scaling["default"])
        assert delta > 0 and math.isfinite(delta)
        result[name] = dict(frobenius=delta)
    assert len(result) == 196
    return result


def state_signature(net):
    student = tuple(
        (n, p.requires_grad, p.grad is not None) for n, p in net.named_parameters()
    )
    flags = tuple(m.training for m in net.modules())
    return net.active_adapter, student, flags


def rng_signature(devices):
    raw = hashlib.sha256()
    raw.update(torch.random.get_rng_state().numpy().tobytes())
    for d in devices:
        raw.update(torch.cuda.get_rng_state(d).numpy().tobytes())
    raw.update(repr(random.getstate()).encode())
    alg, v, n, c, h = np.random.get_state()
    raw.update(v.tobytes())
    raw.update(repr((alg, n, c, h)).encode())
    return raw.hexdigest()


@contextmanager
def review_guard(net):
    """Contain any model mode change or RNG consumption within the private review."""
    devices = sorted(
        {p.device.index for p in net.parameters() if p.device.type == "cuda"}
    )
    before = state_signature(net)
    assert before[0] == "default"
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    rng = rng_signature(devices)
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        for mod, mode in zip(net.modules(), before[2], strict=True):
            mod.training = mode
        assert state_signature(net) == before and rng_signature(devices) == rng


def route_after_sampling(tok, tr, net, row, p, s, arm):
    assert p == tr.op.ids(tok, row["public"])
    text = tok.decode(s)
    claim = inspect_claim(row, text)
    loc = placement(
        claim, text, s, lambda a: tok.encode(a, add_special_tokens=False), tok.decode
    )
    decision = None
    if arm in ("self", "checked"):
        with review_guard(net), torch.no_grad():
            decision = critic(tok, tr.op.ids, lambda a, b: tr.frozen(net, a, b), claim)
    route = routing(claim, decision["label"] if decision else "D", False)[arm]
    original = row["teacher"]
    teacher = (
        original
        if route == "baseline"
        else add_notice(original, claim, route == "generic")
    )
    assert teacher[1]["content"].startswith(original[1]["content"])
    return teacher, dict(
        id=row["id"],
        route=route,
        claim=claim,
        slot=loc,
        self_review=decision,
        prefix_sha=digest(p),
        tokens_sha=digest(s),
        original_teacher_sha=digest(tr.op.ids(tok, original)),
        teacher_sha=digest(tr.op.ids(tok, teacher)),
    )


def routed_sample(sample, net, tok, tr, fit, out, arm):
    offset = 0
    previous = {}

    def wrapped(model, tokenizer, prompts, limit, fixed):
        nonlocal offset
        assert (
            net is model
            and tok is tokenizer
            and len(prompts) == 4
            and limit == 192
            and not fixed
        )
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.initial_seed() == 42 + offset
        batch = fit[offset : offset + 4]
        assert [tr.op.ids(tok, x["public"]) for x in batch] == prompts
        assert len({x["id"] for x in batch}) == 4
        # The sampler sees only deployment messages. The real generated sequence is
        # passed back untouched; the gate never edits a student or CE input.
        ss = sample(model, tokenizer, prompts, limit, fixed)
        state = state_signature(net)
        devices = sorted(
            {p.device.index for p in net.parameters() if p.device.type == "cuda"}
        )
        rng = rng_signature(devices)
        assert state[0] == "default" and net.training
        for r, p, s in zip(batch, prompts, ss, strict=True):
            assert r["id"] not in previous and s and len(s) <= limit
            previous[r["id"]] = r["teacher"]
            new, record = route_after_sampling(tok, tr, net, r, p, s, arm)
            r["teacher"] = new
            tr.append(out / "feedback.jsonl", record)
        assert state_signature(net) == state and rng_signature(devices) == rng
        tr.append(
            out / "guards.jsonl",
            dict(
                offset=offset,
                current_adapter=state[0],
                requires_grad=sum(v[1] for v in state[1]),
                mode_and_params_equal=True,
                rng_before=rng,
                rng_after=rng_signature(devices),
                self_critic=arm in ("self", "checked"),
            ),
        )
        offset += 4
        return ss

    return wrapped, previous


@torch.inference_mode()
def generate(net, tok, tr, dev, out):
    assert net.active_adapter == "test"
    net.eval()
    for i in range(0, len(dev), 12):
        batch = dev[i : i + 12]
        ps = [tr.op.ids(tok, r["public"]) for r in batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ss = tr.generate(net, ps, tok)
        for x, p, s in zip(batch, ps, ss, strict=True):
            assert len(p) + 192 <= 32768 and len(s) <= 192
            tr.append(
                out / "responses.jsonl",
                dict(
                    id=x["id"],
                    prediction=x["prediction"],
                    prompt=p,
                    tokens=s,
                    content=tok.decode(s, skip_special_tokens=True),
                ),
            )
        print("responses", i + len(batch), flush=True)


def run(net, tok, tr, warm, fit, dev, parent, out, cfg, params):
    # Pinned local copies of the B0 instrumented loop and original DK joint loop.
    import b0
    import original

    assert b0.ref is original and original.bridge is tr.bridge
    assert (
        cfg["method"] == "forward3"
        and os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    )
    assert (
        cfg["batch"] == 4
        and cfg["lr"] == 5e-5
        and cfg["seed"] == 42
        and cfg["limit"] == 192
    )
    torch.use_deterministic_algorithms(True)
    before = init_student(net, warm, parent, cfg)
    assert list(map(id, params)) == [id(p) for p in net.parameters() if p.requires_grad]
    arm = cfg["arm"]
    initial = digest(fit)
    sampler, prior = routed_sample(original.bridge.sample, net, tok, tr, fit, out, arm)
    with patch.object(original.bridge, "sample", sampler):
        steps, teacher_norms = b0.train(
            net, tok, fit, params, parent, out, "joint", cfg["smoke"]
        )
    assert steps * 4 == len(fit) == len(prior)
    for row in fit:
        row["teacher"] = prior[row["id"]]
    assert digest(fit) == initial
    norms = effective_change(net, warm, before)
    if cfg["student"] == "sft420":
        assert all(
            math.isclose(norms[k]["frobenius"], z["frobenius"], rel_tol=1e-8)
            for k, z in teacher_norms.items()
        )
    tr.append(
        out / "snapshot.jsonl",
        dict(
            teacher=warm.validate(parent),
            student=cfg["student_sha"],
            steps=steps,
            seed=cfg["seed"],
            rows=digest(fit),
            reload=True,
            deterministic=True,
            teacher_l2=math.sqrt(
                sum(z["frobenius"] ** 2 for z in teacher_norms.values())
            ),
            student_l2=math.sqrt(sum(z["frobenius"] ** 2 for z in norms.values())),
        ),
    )
    generate(net, tok, tr, dev, out)
    return steps, norms
