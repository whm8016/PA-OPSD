"""Run a prepared offline payload, with an immutable 420-SFT teacher."""

import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path


def read(name):
    return json.loads(Path(name).read_text("utf8"))


def rows(name):
    return [json.loads(x) for x in Path(name + ".jsonl").read_text("utf8").splitlines()]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def execute():
    assert __debug__ and len(sys.argv) == 3
    out = Path("result")
    out.mkdir()
    start = time.time()
    cfg = read("bind.json")
    for f, h in cfg["sha"].items():
        assert sha(f) == h, f
    with zipfile.ZipFile("code.zip") as z:
        assert all(
            ".." not in n and n.endswith(".py") and not n.startswith("/")
            for n in z.namelist()
        )
        z.extractall()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoTokenizer
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from scripts.experiments.action_distillation.provenance import verified_base
    from scripts.experiments.study_cards.plan_a import train as tr
    from scripts.experiments.study_cards.plan_a import warm
    import probe

    model, parent = map(Path, sys.argv[1:])
    assert warm.validate(parent) == cfg["parent"] and torch.cuda.is_bf16_supported()
    print("checking base", flush=True)
    pin = verified_base(Path("."), model)
    assert pin["base_revision"] == cfg["revision"] and len(pin["verified"]) == 9
    print("base verified", flush=True)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    assert tok.eos_token_id == 151645
    torch.manual_seed(cfg["seed"])
    net = tr.op.baseline.new_student(model)
    reduce_mlp_peak(net, training_only=True)
    warm.initialize(net, parent)
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0
    warm.audit(net, parent, initial=True)
    params = [p for p in net.parameters() if p.requires_grad]
    assert len(params) == 392
    fit = rows("fit")
    assert len(fit) == 128
    if cfg["smoke"]:
        fit = fit[:4]
    steps = 0
    norms = {}
    overhead = time.time() - start
    if cfg["stage"] == "probe":
        assert cfg["student"] == "sft420" and cfg["student_sha"] == cfg["parent"]
        probe.run(net, tok, tr, fit, rows("trajectories")[: len(fit)], out)
        warm.audit(net, parent, initial=True)
    else:
        import online

        assert cfg["stage"] == "fit"
        dev = rows("dev")
        assert len(dev) == 140 and all(
            set(x) == {"id", "public", "prediction"} for x in dev
        )
        steps, norms = online.run(
            net,
            tok,
            tr,
            warm,
            fit,
            dev[:4] if cfg["smoke"] else dev,
            parent,
            out,
            cfg,
            params,
        )
    done = dict(
        stage=cfg["stage"],
        arm=cfg["arm"],
        smoke=cfg["smoke"],
        steps=steps,
        seed=cfg["seed"],
        params=len(params),
        norms=norms,
        teacher=warm.validate(parent),
        student=cfg["student_sha"],
        bind=sha("bind.json"),
        n=len(fit),
        peak=torch.cuda.max_memory_allocated(),
        seconds=time.time() - start,
        overhead=overhead,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        verified_base=pin["base_revision"],
        files=len(pin["verified"]),
        api=0,
    )
    (out / "done.json").write_text(json.dumps(done, allow_nan=False), "utf8")


if __name__ == "__main__":
    execute()
