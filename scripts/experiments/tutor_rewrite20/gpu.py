"""Shared frozen adapter. Generate within the remaining budget, then replay only the new suffix."""

import os
import sys
import time
import json
import zipfile
import hashlib
from pathlib import Path

ARMS = ("public", "generic", "own", "dk", "clue")


def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generate(net, prompts, tok, width, budgets):
    """content_compare.generate, with a common left-pad width for all five arms."""
    import torch

    device = next(net.parameters()).device
    pad = tok.eos_token_id
    assert (
        len(prompts) in (1, 12)
        and max(map(len, prompts)) <= width
        and width + max(budgets) <= 32768
        and len(budgets) == len(prompts)
        and min(budgets) > 0
    )
    inputs = torch.full((len(prompts), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(inputs)
    for i, tokens in enumerate(prompts):
        inputs[i, -len(tokens) :] = torch.tensor(tokens, device=device)
        mask[i, -len(tokens) :] = 1
    from transformers import StoppingCriteria, StoppingCriteriaList

    limits = torch.tensor(budgets, device=device)

    class Budget(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return (input_ids.shape[1] - width) >= limits

    output = net.generate(
        inputs,
        attention_mask=mask,
        max_new_tokens=max(budgets),
        stopping_criteria=StoppingCriteriaList([Budget()]),
        do_sample=False,
        pad_token_id=pad,
        use_cache=True,
    )
    assert torch.equal(inputs, output[:, :width]) and output.shape[1] <= width + max(
        budgets
    )
    eos = net.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos or [pad])
    sequences = []
    for tokens, budget in zip(output[:, width:].tolist(), budgets, strict=True):
        length = next(
            (i + 1 for i, t in enumerate(tokens[:budget]) if t in stops), budget
        )
        assert (
            all(x == pad for x in tokens[length:])
            and length <= budget <= 192
            and len(tokens) >= length
        )
        sequences.append(tokens[:length])
    return sequences, sorted(stops)


def validate(rows, tok, tr):
    assert len(rows) in (1, 12)
    width = max(len(p) + len(x["prefix"]) for x in rows for p in x["prompts"].values())
    for x in rows:
        assert tuple(x["chats"]) == tuple(x["prompts"]) == ARMS
        assert set(x) == {"i", "id", "width", "batch", "chats", "prompts", "prefix"}
        assert x["width"] == width and x["batch"] == x["i"] // 12
        assert 0 < len(x["prefix"]) < 192 and tok.eos_token_id not in x["prefix"]
        for arm in ARMS:
            assert tr.op.ids(tok, x["chats"][arm]) == x["prompts"][arm]
        assert len(x["prompts"]["generic"]) == len(x["prompts"]["clue"])
    return width


def replay(net, prompt, suffix):
    """Causal one-step shift. Only suffix token positions are gathered."""
    import torch

    sequence = torch.tensor(
        [prompt + suffix[:-1]], device=next(net.parameters()).device
    )
    device = sequence.device
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        logits = net(
            input_ids=sequence, logits_to_keep=len(suffix), use_cache=False
        ).logits[0]
    assert logits.shape[0] == len(suffix) > 0
    label = torch.tensor(suffix, device=device)[:, None]
    lp = logits.float().log_softmax(-1).gather(1, label).flatten()
    assert torch.isfinite(lp).all()
    return lp.tolist()


def check_pair(net, t_prompt, s_prompt, suffix):
    t = replay(net, t_prompt, suffix)
    s = replay(net, s_prompt, suffix)
    if t_prompt == s_prompt:
        assert t == s
    return dict(
        teacher=t,
        student=s,
        delta=[a - b for a, b in zip(t, s, strict=True)],
        first_t=len(t_prompt) - 1,
        first_s=len(s_prompt) - 1,
    )


def execute():
    assert __debug__ and len(sys.argv) == 3
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    started = time.time()
    out = Path("result")
    out.mkdir()
    cfg = json.loads(Path("bind.json").read_text("utf8"))
    assert (
        cfg["steps"] == 0
        and cfg["stage"] == "probe"
        and cfg["batch"] == 12
        and cfg["limit"] == 192
        and cfg["seed"] == 42
    )
    assert tuple(cfg["arms"]) == ARMS
    for name, h in cfg["sha"].items():
        assert sha(name) == h, name
    with zipfile.ZipFile("code.zip") as z:
        assert all(
            (
                n.startswith("scripts/")
                or n in {"data_collator.py", "opsd_trainer.py", "pa_opsd_collator.py"}
            )
            and ".." not in n
            and n.endswith(".py")
            for n in z.namelist()
        )
        z.extractall()
    import torch
    from transformers import AutoTokenizer
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from scripts.experiments.action_distillation.provenance import verified_base
    from scripts.experiments.study_cards.plan_a import train as tr
    from scripts.experiments.study_cards.plan_a import warm

    model, parent = map(Path, sys.argv[1:])
    assert torch.cuda.is_bf16_supported() and warm.validate(parent) == cfg["parent"]
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    pin = verified_base(Path("."), model)
    assert pin["base_revision"] == cfg["revision"] and len(pin["verified"]) == 9
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    assert tok.eos_token_id == 151645
    net = tr.op.baseline.new_student(model)
    reduce_mlp_peak(net, training_only=True)
    warm.initialize(net, parent)
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0
    warm.audit(net, parent, initial=True)
    assert len([p for p in net.parameters() if p.requires_grad]) == 392
    net.eval()
    net.set_adapter("snapshot")
    net.requires_grad_(False)
    assert (
        not net.training
        and net.active_adapter == "snapshot"
        and not any(p.requires_grad for p in net.parameters())
    )
    jobs = [json.loads(t) for t in Path("jobs.jsonl").read_text("utf8").splitlines()]
    assert len(jobs) == cfg["n"] == (12 if cfg["smoke"] else 37)
    assert [x["i"] for x in jobs] == list(range(len(jobs)))
    n = 0
    sizes = []
    stops = None
    controls = 0
    repeats = 0
    cost = time.time() - started
    with (
        torch.inference_mode(),
        (out / "rewrites.jsonl").open("x", encoding="utf8") as stream,
    ):
        for offset in range(0, len(jobs), 12):
            batch = jobs[offset : offset + 12]
            w = validate(batch, tok, tr)
            sizes.append(len(batch))
            trajectories = [{} for _ in batch]
            for arm in ARMS:
                ps = [t["prompts"][arm] + t["prefix"] for t in batch]
                budgets = [192 - len(t["prefix"]) for t in batch]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    generated, stop_ids = generate(net, ps, tok, w, budgets)
                if stops is not None:
                    assert stops == stop_ids
                stops = stop_ids
                for item, p, seq, x in zip(
                    trajectories, ps, generated, batch, strict=True
                ):
                    item[arm] = dict(
                        prompt=p,
                        tokens=seq,
                        content=tok.decode(seq, skip_special_tokens=True),
                        **check_pair(net, p, x["prompts"]["public"] + x["prefix"], seq),
                    )
                    n += 1
                print(
                    "suffix",
                    offset + len(batch),
                    arm,
                    round(time.time() - started, 2),
                    flush=True,
                )
            for x, outputs in zip(batch, trajectories, strict=True):
                for a in ("own", "dk"):
                    if x["prompts"][a] == x["prompts"]["generic"]:
                        controls += 1
                        repeats += int(outputs[a] == outputs["generic"])
                        assert controls == repeats, ("fallback changed", x["i"], a)
                print(
                    json.dumps(
                        dict(
                            i=x["i"],
                            id=x["id"],
                            batch=x["batch"],
                            width=w,
                            outputs=outputs,
                        ),
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                    file=stream,
                )
            stream.flush()
    assert net.active_adapter == "snapshot" and not any(
        p.requires_grad or p.grad is not None for p in net.parameters()
    )
    net.set_adapter("default")
    warm.audit(net, parent, initial=True)
    result = dict(
        stage="probe",
        steps=0,
        api=0,
        smoke=cfg["smoke"],
        n=len(jobs),
        responses=n,
        batches=sizes,
        seed=cfg["seed"],
        arms=ARMS,
        bind=sha("bind.json"),
        warm=warm.validate(parent),
        base=pin["base_revision"],
        files=len(pin["verified"]),
        params=392,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        stops=stops,
        controls=controls,
        repeats=repeats,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        peak=torch.cuda.max_memory_allocated(),
        seconds=time.time() - started,
        overhead=cost,
    )
    (out / "done.json").write_text(json.dumps(result, allow_nan=False), "utf8")


if __name__ == "__main__":
    execute()
