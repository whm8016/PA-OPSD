import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from cases import ACTIONS, advice, chat, mine, rows
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer

from scripts.experiments.study_cards import content_opsd as op

ref = Path("../../bridge_opd_20261213_r3")
modeldir = Path.home() / "opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
start = ref / "online/adapter/adapter_model.safetensors"


def save(name, obj):
    Path(name + ".json").write_text(json.dumps(obj, ensure_ascii=False, indent=1))


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def restore(f):
    state = load_file(str(f))
    a = set_peft_model_state_dict(net, state)
    assert not a.unexpected_keys and not any("lora_" in k for k in a.missing_keys)
    for n, p in net.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.detach().cpu(), state[n.replace(".default.", ".")])
    net.eval()


def init():
    global net, tok, abc
    assert (
        sha(start) == "fb4d8eb48c94939a2dc7b097d511b4963d4bbf2c5e2cb9b8aa15b22111801be1"
    )
    b = op.verified_base(ref / "pin", modeldir)
    tok = AutoTokenizer.from_pretrained(
        modeldir, local_files_only=True, padding_side="left"
    )
    abc = [tok.encode(a, add_special_tokens=False)[0] for a in ACTIONS]
    assert [tok.decode([i]) for i in abc] == list(ACTIONS)
    net = op.baseline.new_student(modeldir)
    for mod in net.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0
    restore(start)
    save(
        "config",
        {
            "teacher": sha(start),
            "base": b["base_revision"],
            "alphabet": abc,
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "args": sys.argv,
            "modules": sum(p.requires_grad for p in net.parameters()),
            "code": sha(Path(__file__)),
            "data": sha(Path("data03/manifest.json")),
        },
    )
    print("ready", flush=True)


def ids(x, kind="bare", skill=None, style=0):
    if kind in ("compact", "explicit", "extract", "wrong"):
        from program import compact

        return op.ids(tok, compact(x, kind, skill))
    return op.ids(tok, chat(x, advice(x, kind, skill), style))


def batch(ps):
    w = max(map(len, ps))
    assert w <= 1024
    a = torch.full((len(ps), w), tok.pad_token_id, device="cuda", dtype=torch.long)
    m = torch.zeros_like(a)
    for i, p in enumerate(ps):
        a[i, -len(p) :] = torch.tensor(p, device=a.device)
        m[i, -len(p) :] = 1
    return a, m


def logits(ps, full=False):
    a, m = batch(ps)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = (
            net(
                input_ids=a,
                attention_mask=m,
                position_ids=(m.cumsum(-1) - 1).clamp_min(0),
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .float()
        )
    return out if full else out[:, abc]


@torch.no_grad()
def evaluate(xs, name, kind="bare", skill=None, style=0, bs=14):
    net.eval()
    ps = [ids(x, kind, skill, style) for x in xs]
    z = torch.cat([logits(ps[i : i + bs], True) for i in range(0, len(ps), bs)])
    p = z[:, abc].softmax(1).tolist()
    a = z[:, abc].argmax(1).tolist()
    mass = z.softmax(1)[:, abc].sum(1).tolist()
    raw = z.argmax(1).tolist()
    res = [
        {"id": x["id"], "g": x["g"], "a": y, "p": w, "raw": t, "mass": r, "tokens": u}
        for x, y, w, t, r, u in zip(xs, a, p, raw, mass, ps, strict=True)
    ]
    save(name, res)
    cor = np.array([x["g"] == y for x, y in zip(xs, a)]).reshape(-1, 6)
    metrics = [int(cor.all(1).sum()), *map(int, cor.sum(0))]
    print(name, len(xs) // 6, metrics, "mass", round(np.mean(mass), 3), flush=True)
    return res, metrics


def admission(r):
    train = rows("source" + str(r))
    pred, _ = evaluate(train, "source")
    skill = mine(train, [z["a"] for z in pred])
    save("skill", skill)
    gate = rows("gate" + str(r))
    perf = {}
    for k in ("bare", "generic", "plain", "sham", "manual", "static", "match"):
        _, perf[k] = evaluate(gate, "gate_" + k, k, skill)
    passed = (
        bool(skill["chosen"])
        and perf["match"][0] > max(perf[k][0] for k in ("bare", "generic", "sham"))
        and perf["match"][1] >= perf["bare"][1]
    )
    save("admission", {"passed": passed, "metrics": perf})
    return passed, skill


if __name__ == "__main__":
    init()
    if sys.argv[1] == "probe":
        xs = rows("source1")[:6]
        evaluate(xs, "smoke")
        with torch.no_grad():
            assert all(torch.isfinite(logits([ids(x)])).all() for x in xs)
        admission(1)
