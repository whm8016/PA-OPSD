"""Zero-update forced continuation probe. Never generate or train on these prompts."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

PANEL = "daf241058a1b6e68a70570fa9df5acd7bae97cf4ab213a9929fb62ef7db4da6d"
WEIGHT = "8618589cd03e00b78522101ced1e9109430f35f98a5468ce6e16e5a60da95246"
PIN = "019c6ba25a77cd8ef587990201815cea31ac1fb3b9a373b13068d0a76ef164d7"
BASE = "a09a35458c702b33eeacc393d103063234e8bc28"
LABELS = [32664, 28726]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bind(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def write(p, value):
    with p.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def rows(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def cases(fit, arm):
    assert arm in ("B", "E")
    assert len(fit) == 128 and bind([[r["id"], r["public"]] for r in fit]) == PANEL
    tests = []
    for idx, r in enumerate(fit, 1):
        public = r["public"]
        chat = public if arm == "B" else r["teachers"]["E"]
        assert chat[0] == public[0] and chat[1]["content"].startswith(public[1]["content"])
        if "teachers" in r:
            assert public == r["teachers"]["B"]
        pre, tail = public[1]["content"].split("学情记录\n")
        card = json.loads(tail.splitlines()[0])
        history = card["可引用历史"]
        ids = Counter(v.splitlines()[0] for v in history)
        assert history
        for pos, (item, origin) in enumerate(zip(history, card["原始历史位置"], strict=True), 1):
            q = item.splitlines()[0]
            gold = item.split("结果: ")[-1]
            assert gold in ("正确", "错误")
            prefix = f"小同学，学情记录中第{pos}条旧题{q}，你当时答"
            tests.append((chat, dict(index=idx, id=r["id"], current=pre.splitlines()[1],
                old=q, pos=pos, source=origin, unique=ids[q] == 1, diagnosis=r["prediction"],
                prefix=prefix, chat_hash=bind(chat), right=gold == "正确")))
    assert len(tests) == 450 and sum(t["right"] for _, t in tests) == 313
    return tests


def run(a):
    import torch
    from transformers import AutoTokenizer
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from scripts.experiments.study_cards import content_opsd as op
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    tests = cases(rows(a.fit), a.arm)
    weight = a.adapter / "adapter_model.safetensors"
    assert digest(weight) == WEIGHT
    assert digest(a.adapter / "adapter_config.json") == "3d16c22dc60ff00b7b06c8512bd40928b5789d28351365ec88f046412d1d5040"
    receipt = op.verified_base(a.pin, a.base)
    assert bind(receipt) == PIN and receipt["base_revision"] == BASE
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    net = op.baseline.new_student(a.base)
    reduce_mlp_peak(net, training_only=False)
    saved = load_file(str(weight))
    set_peft_model_state_dict(net, saved, adapter_name="default")
    net.requires_grad_(False).eval()
    def check():
        count = 0
        assert net.active_adapter == "default" and not net.training
        for n, p in net.named_parameters():
            assert p.grad is None and not p.requires_grad
            if "lora_" in n:
                assert torch.equal(saved[n.replace(".default.", ".")], p.detach().cpu())
                count += p.numel()
        assert count == 20185088 == sum(p.numel() for p in saved.values())
    check()
    tasks = []
    prompts = {}
    for chat, test in tests:
        key = test["chat_hash"]
        if key not in prompts:
            prompts[key] = op.ids(tok, chat)
        suffix = tok.encode(test["prefix"], add_special_tokens=False)
        for word, label in zip("对错", LABELS, strict=True):
            assert tok.encode(test["prefix"] + word, add_special_tokens=False) == suffix + [label]
        seq = prompts[key] + suffix
        assert 0 < len(seq) < 32768
        tasks.append((seq, test))
    tasks.sort(key=lambda t: len(t[0]))
    write(a.out / "prompts.json", prompts)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), (a.out/"scores.jsonl").open("x",encoding="utf8") as f:
        for j in range(0, len(tasks), 4):
            chunk = tasks[j:j+4]
            width = len(chunk[-1][0])
            x = torch.full((len(chunk), width), tok.eos_token_id, device="cuda", dtype=torch.long)
            m = torch.zeros_like(x)
            for k, (seq, _) in enumerate(chunk):
                x[k, -len(seq):] = torch.tensor(seq, device=x.device)
                m[k, -len(seq):] = 1
            z = net(input_ids=x, attention_mask=m, position_ids=(m.cumsum(-1)-1).clamp_min(0),
                    logits_to_keep=1, use_cache=False).logits[:, -1].float()
            assert torch.isfinite(z).all()
            for (seq, t), logits in zip(chunk, z[:, LABELS].tolist(), strict=True):
                print(json.dumps(dict(**t, length=len(seq), tokens=bind(seq), logits=logits),
                                 ensure_ascii=False), file=f, flush=True)
            if j % 40 == 0:
                print(a.arm, j + len(chunk), len(tasks), flush=True)
    check()
    assert digest(weight) == WEIGHT
    write(a.out/"done.json", dict(n=128, events=len(tasks), arm=a.arm, adapter=WEIGHT, base=BASE,
          fit=digest(a.fit), panel=PANEL, script=digest(Path(__file__)), labels=LABELS,
          scores=digest(a.out/"scores.jsonl"), prompts=digest(a.out/"prompts.json"),
          api=0, updates=0, frozen=True, seed=42, peak=torch.cuda.max_memory_allocated()))


def compare(a):
    from probe_compare import audit
    audit(a, cases, digest, rows, write, WEIGHT, BASE, PANEL, LABELS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "adapter", "pin", "fit", "out"):
        parser.add_argument("--"+name, type=Path, required=name in ("fit", "out"))
    parser.add_argument("--arm", choices=["B","E"])
    parser.add_argument("--compare", nargs=2, type=Path)
    args = parser.parse_args()
    assert __debug__
    args.out.mkdir(parents=True, exist_ok=False)
    if args.compare:
        compare(args)
    else:
        run(args)
