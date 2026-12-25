"""GPU-only forward. No gold labels, optimizer, update, or judge."""

import sys, json, torch
from pathlib import Path
from transformers import AutoTokenizer
from original import ids, verified_base, digest, generate, new_student

assert __debug__
here = Path.cwd()
modelpath = Path(sys.argv[1])
out = Path("result")
out.mkdir()


def save(name, value):
    (out / name).write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")


cfg = json.loads(Path("bind.json").read_text())
assert all(digest(Path(f)) == h for f, h in cfg["files"].items())
pin = verified_base(here, modelpath)
tok = AutoTokenizer.from_pretrained(modelpath, local_files_only=True)
tasks = [json.loads(l) for l in Path("tasks.jsonl").read_text("utf8").splitlines()]
assert len(tasks) == 154 and all(ids(tok, t["chat"]) == t["prompt"] for t in tasks)
model = new_student(modelpath).requires_grad_(False).eval()
assert not any(x.requires_grad or x.grad is not None for x in model.parameters())
save(
    "config.json",
    dict(
        bind=digest(Path("bind.json")),
        pin=pin,
        trainable=0,
        adapter_disabled=True,
        nf4=True,
        batch=4,
        greedy=True,
        seed=42,
        cap=192,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
    ),
)


def version():
    return [(n, t.data_ptr(), t._version) for n, t in model.named_parameters()]


with (
    torch.inference_mode(),
    model.disable_adapter(),
    torch.autocast("cuda", dtype=torch.bfloat16),
    (out / "responses.jsonl").open("x", encoding="utf8") as stream,
):
    before = version()
    for short in (True, False):
        group = [t for t in tasks if (t["i"] in cfg["smoke"]) == short]
        assert len(group) == (9 if short else 145)
        for j in range(0, len(group), 4):
            batch = group[j : j + 4]
            texts = generate(model, [t["prompt"] for t in batch], tok)
            for t, tokens in zip(batch, texts, strict=True):
                reply = tok.decode(tokens, skip_special_tokens=True)
                v = dict(
                    i=t["i"],
                    arm=t["arm"],
                    prompt=t["prompt"],
                    tokens=tokens,
                    content=reply,
                )
                print(json.dumps(v, ensure_ascii=False), file=stream, flush=True)
                if short:
                    assert reply.strip() and len(tokens) <= 192
            print(
                "smoke" if short else "main",
                j + len(batch),
                "/",
                len(group),
                flush=True,
            )
        assert version() == before and not any(
            x.grad is not None for x in model.parameters()
        )
        if short:
            save("smoke.json", dict(n=9, updates=0, api=0))
save(
    "done.json",
    dict(
        updates=0,
        sha=digest(out / "responses.jsonl"),
        peak=torch.cuda.max_memory_allocated(),
        api=0,
    ),
)
