import json, hashlib, sys, os, time, subprocess
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from scripts.experiments.study_cards import content_opsd as op
from scripts.experiments.study_cards.plan_a import warm
from . import task as t

root = Path.cwd()
panel = root / "panel"
home = Path.home() / "opsd-bupt"
base = home / "models/qwen2.5-7b-instruct-a09a354"
start = home / "runs/warm420_bupt_20261215_r1/neutral420/adapter"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(f, x):
    with (out / (f + ".json")).open("x", encoding="utf8") as a:
        json.dump(x, a, ensure_ascii=False, allow_nan=False)


def init(dest):
    global net, tok, out
    out = Path(dest)
    out.mkdir()
    assert __debug__
    check = t.read(panel / "manifest.json")
    for k, v in check["files"].items():
        assert sha(panel / k) == v
    t.load(panel)
    pin = op.verified_base(root / "pin", base)
    assert (
        sha(start / "adapter_model.safetensors")
        == "a946c09ee5550602271a5f406b48c6de728976ec6274e888b431c13a315b8b21"
    )
    assert (
        sha(start / "adapter_config.json")
        == "c1275d565008c0f52b99d072a9cd4d94bc5d9832264c7bfa792dec2d38011a5e"
    )
    tok = AutoTokenizer.from_pretrained(
        base, local_files_only=True, padding_side="left"
    )
    net = op.baseline.new_student(base)
    for mod in net.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0
    warm.initialize(net, start)
    net.eval()
    save(
        "config",
        dict(
            pin=pin,
            start=sha(start / "adapter_model.safetensors"),
            data=sha(panel / "manifest.json"),
            args=sys.argv,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            bf16=torch.cuda.is_bf16_supported(),
            python=sys.version,
            code={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
            device=subprocess.check_output(["nvidia-smi"], text=True),
        ),
    )
    print("ready", time.ctime(), flush=True)


def ids(m):
    return op.ids(tok, m)


@torch.no_grad()
def gen(ps, limit=64, bs=16):
    net.eval()
    result = [None] * len(ps)
    order = sorted(range(len(ps)), key=lambda i: len(ps[i]))
    for off in range(0, len(order), bs):
        idx = order[off : off + bs]
        w = max(len(ps[i]) for i in idx)
        assert w + limit <= 8192
        a = torch.full((len(idx), w), tok.pad_token_id, device="cuda", dtype=torch.long)
        mask = torch.zeros_like(a)
        for u, i in enumerate(idx):
            a[u, -len(ps[i]) :] = torch.tensor(ps[i], device="cuda")
            mask[u, -len(ps[i]) :] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net.generate(
                input_ids=a,
                attention_mask=mask,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                max_new_tokens=limit,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
        for i, v in zip(idx, y[:, w:].tolist(), strict=True):
            if tok.eos_token_id in v:
                v = v[: v.index(tok.eos_token_id) + 1]
            result[i] = v
    return result


def report(xs, tag, rule=None, limit=64):
    ps = [ids(t.teach(x, rule)) for x in xs]
    if rule is None:
        assert all(p == ids(t.public(x)) for x, p in zip(xs, ps, strict=True))
    ys = gen(ps, limit)
    data = []
    for x, p, y in zip(xs, ps, ys, strict=True):
        s = tok.decode(y, skip_special_tokens=True)
        data.append(
            dict(
                uid=x["uid"],
                view=x.get("view", "real"),
                gold=sorted(t.truth(x)),
                prompt=p,
                tokens=y,
                text=s,
                **t.check(x, s),
            )
        )
    save(tag, data)
    print(
        tag,
        len(xs),
        {
            k: sum(i[k] for i in data)
            for k in ("hit", "false", "miss", "leak", "ask", "ok")
        },
        time.ctime(),
        flush=True,
    )
    return data


def pool(name):
    return t.read(panel / (name + ".json"))


if __name__ == "__main__":
    init(sys.argv[1])
    xs = list(t.views(pool("source1")[:4]))
    report(xs, "parent")
    report(
        xs,
        "guided",
        dict(mode="both", lesson="先按知识点筛选不同题号，再剔除没有答对的题。"),
    )
    save("receipt", dict(updates=0))
