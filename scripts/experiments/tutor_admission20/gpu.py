"""Offline, deterministic first-response generation. No optimization or scoring."""

import os
import sys
import time
import json
import zipfile
import hashlib
from pathlib import Path

ARMS = ("public", "generic", "lesson")


def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generate(net, prompts, tok, width):
    """content_compare.generate, with a common left-pad width for all three arms."""
    import torch

    device = next(net.parameters()).device
    pad = tok.eos_token_id
    assert (
        len(prompts) in (3, 12)
        and max(map(len, prompts)) <= width
        and width + 192 <= 32768
    )
    inputs = torch.full((len(prompts), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(inputs)
    for i, tokens in enumerate(prompts):
        inputs[i, -len(tokens) :] = torch.tensor(tokens, device=device)
        mask[i, -len(tokens) :] = 1
    output = net.generate(
        inputs,
        attention_mask=mask,
        max_new_tokens=192,
        do_sample=False,
        pad_token_id=pad,
        use_cache=True,
    )
    assert torch.equal(inputs, output[:, :width]) and output.shape[1] <= width + 192
    eos = net.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos or [pad])
    sequences = []
    for tokens in output[:, width:].tolist():
        length = next((i + 1 for i, t in enumerate(tokens) if t in stops), len(tokens))
        assert all(x == pad for x in tokens[length:]) and length <= 192
        sequences.append(tokens[:length])
    return sequences, sorted(stops)


def validate(rows, tok, tr):
    assert len(rows) in (3, 12)
    width = max(len(p) for x in rows for p in x["prompts"].values())
    for x in rows:
        assert list(x["chats"]) == list(x["prompts"]) == list(ARMS)
        assert set(x) == {"i", "id", "width", "batch", "chats", "prompts"}
        assert x["width"] == width and x["batch"] == x["i"] // 12
        for arm in ARMS:
            assert tr.op.ids(tok, x["chats"][arm]) == x["prompts"][arm]
        a, b, c = (x["prompts"][k] for k in ARMS)
        assert len(b) == len(c) and (
            (a == b == c) or (len(b) == len(a) + 38 and b != c)
        )
    return width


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
    assert len(jobs) == cfg["n"] == (12 if cfg["smoke"] else 147)
    assert [x["i"] for x in jobs] == list(range(len(jobs)))
    n = 0
    sizes = []
    stops = None
    controls = 0
    repeats = 0
    cost = time.time() - started
    with (
        torch.inference_mode(),
        (out / "first.jsonl").open("x", encoding="utf8") as stream,
    ):
        for offset in range(0, len(jobs), 12):
            batch = jobs[offset : offset + 12]
            w = validate(batch, tok, tr)
            sizes.append(len(batch))
            trajectories = [{} for _ in batch]
            for arm in ARMS:
                ps = [t["prompts"][arm] for t in batch]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    generated, stop_ids = generate(net, ps, tok, w)
                if stops is not None:
                    assert stops == stop_ids
                stops = stop_ids
                for item, p, seq in zip(trajectories, ps, generated, strict=True):
                    item[arm] = dict(
                        prompt=p,
                        tokens=seq,
                        content=tok.decode(seq, skip_special_tokens=True),
                    )
                    n += 1
                print(
                    "first",
                    offset + len(batch),
                    arm,
                    round(time.time() - started, 2),
                    flush=True,
                )
            for x, outputs in zip(batch, trajectories, strict=True):
                if x["prompts"]["public"] == x["prompts"]["generic"]:
                    controls += 1
                    repeats += int(
                        outputs["public"] == outputs["generic"] == outputs["lesson"]
                    )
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
