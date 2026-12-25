"""Offline, no network. Use project training routines from pinned bundle."""

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

out = Path("result")
out.mkdir()
cfg = json.loads(Path("bind.json").read_text("utf8"))
for name, h in cfg["sha"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == h
with zipfile.ZipFile("code.zip") as z:
    assert all(
        ".." not in n and n.endswith(".py") and not n.startswith("/")
        for n in z.namelist()
    )
    z.extractall()
from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
from scripts.experiments.study_cards.plan_a import train as tr
from scripts.experiments.study_cards.plan_a import warm

model, parent = map(Path, sys.argv[1:])
assert warm.validate(parent) == cfg["parent"] and torch.cuda.is_bf16_supported()
torch.manual_seed(42)


def read(k):
    return [json.loads(l) for l in Path(k + ".jsonl").read_text("utf8").splitlines()]


tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
net = tr.op.baseline.new_student(model)
reduce_mlp_peak(net, training_only=True)
warm.initialize(net, parent)
for m in net.modules():
    if isinstance(m, torch.nn.Dropout):
        m.p = 0
params = [p for p in net.parameters() if p.requires_grad]
warm.audit(net, parent, initial=True)
assert len(params) == 392
start = time.time()


@torch.inference_mode()
def gen(ls, name, b=12):
    net.eval()
    for i in range(0, len(ls), b):
        batch = ls[i : i + b]
        ps = [tr.op.ids(tok, x["public"]) for x in batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ss = tr.generate(net, ps, tok)
        assert len(ss) == len(ps)
        for x, p, s in zip(batch, ps, ss):
            tr.append(
                out / (name + ".jsonl"),
                dict(
                    id=x["id"],
                    prediction=x["prediction"],
                    prompt=p,
                    tokens=s,
                    content=tok.decode(s, skip_special_tokens=True),
                ),
            )
        print(name, i + len(batch), round(time.time() - start, 1), flush=True)


arm = cfg["arm"]
smoke = cfg["smoke"]
n = 0
norms = {}
fit = read("fit")
if smoke:
    fit = fit[:4]
if arm in ("draft", "revise"):
    gen(fit, arm)
    if arm == "draft" and not smoke and Path("self.jsonl").exists():
        gen(read("self"), "self")
    warm.audit(net, parent, initial=True)
else:
    import learn

    n, norms = learn.train(net, tok, fit, params, parent, out, arm, smoke)
    dev = read("dev")
    gen(dev[:4] if smoke else dev, "responses", 12)
done = dict(
    arm=arm,
    smoke=smoke,
    steps=n,
    params=len(params),
    teacher=warm.validate(parent),
    norms=norms,
    peak=torch.cuda.max_memory_allocated(),
    seconds=time.time() - start,
    gpu=torch.cuda.get_device_name(),
    torch=torch.__version__,
    seed=42,
)
(out / "done.json").write_text(json.dumps(done, allow_nan=False))
