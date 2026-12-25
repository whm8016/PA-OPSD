"""Zero-update, frozen-adapter, deployed-input replay."""

import hashlib, json, sys, zipfile, time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from peft import set_peft_model_state_dict


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


out = Path("result")
out.mkdir()
cfg = json.loads(Path("bind.json").read_text("utf8"))
for name, h in cfg["files"].items():
    assert sha(name) == h
with zipfile.ZipFile("code.zip") as z:
    assert all(
        ".." not in n and n.endswith(".py") and not n.startswith("/")
        for n in z.namelist()
    )
    z.extractall()
from scripts.experiments.study_cards.plan_a import train as tr, warm
from scripts.experiments.action_distillation.mlp import reduce_mlp_peak

model = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
torch.manual_seed(42)
net = tr.op.baseline.new_student(model)
reduce_mlp_peak(net, training_only=True)
assert cfg["limit"] == tr.CONTENT_LIMIT == 512
stops = set(net.generation_config.eos_token_id)
assert stops == {151643, 151645}
print("Environment", torch.__version__, torch.cuda.get_device_name(), stops, flush=True)
start = time.time()


@torch.inference_mode()
def evaluate(arm, meta):
    path = Path.home() / "opsd-bupt/runs" / meta["remote"]
    assert sha(path / "adapter_model.safetensors") == meta["weights"]
    assert sha(path / "adapter_config.json") == meta["config"]
    saved = warm.weights(path)
    set_peft_model_state_dict(net, saved, adapter_name="default")
    net.eval().requires_grad_(False)
    assert net.active_adapter == "default"

    def check():
        params = {
            n.replace(".default.", "."): p
            for n, p in net.named_parameters()
            if ".default." in n and ".lora_" in n
        }
        assert len(params) == 392 and params.keys() == saved.keys()
        assert all(torch.equal(p.cpu(), saved[n]) for n, p in params.items())
        assert not any(p.requires_grad or p.grad is not None for p in net.parameters())

    check()
    dev = [json.loads(s) for s in Path(arm + ".jsonl").read_text("utf8").splitlines()]
    size = cfg["batch"][arm]
    assert size == (12 if arm in ("ce", "demo") else 4)
    for i in range(0, len(dev), size):
        batch = dev[i : i + size]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            answers = tr.generate(
                net, [x["prompt"] for x in batch], tok, max_new_tokens=cfg["limit"]
            )
        for x, t in zip(batch, answers, strict=True):
            assert (
                0 < len(t) <= 512
                and not set(t[:-1]) & stops
                and (len(t) == 512 or t[-1] in stops)
            )
            tr.append(
                out / (arm + ".jsonl"),
                dict(
                    **x,
                    tokens=t,
                    content=tok.decode(t, skip_special_tokens=True),
                    finish="eos" if t[-1] in stops else "length",
                ),
            )
        print(
            arm,
            i + len(batch),
            round(time.time() - start, 1),
            [len(t) for t in answers],
            flush=True,
        )
    check()


for arm, m in cfg["groups"].items():
    evaluate(arm, m)
(out / "done.json").write_text(
    json.dumps(
        dict(
            bind=sha("bind.json"),
            updates=0,
            limit=512,
            seconds=time.time() - start,
            memory=torch.cuda.max_memory_allocated(),
            stops=sorted(stops),
            frozen=True,
        )
    )
)
