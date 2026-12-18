"""Build paired prompts with unseen decade numbers, without any development label."""

import json
import random
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from ..grounded_opd.align import fields
from ..lesson_rank.pack import ALIGN, OLD, ROOT, WARM, extract, load, read, sha, write

ARMS = [WARM / "sft420", OLD / "uniform", ALIGN / "paired"]
CUE = "查看记录，你之前做过["


def prompt(tok, chat):
    return tok.encode(
        "".join(
            "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
            for m in chat
        )
        + "<|im_start|>assistant\n",
        add_special_tokens=False,
    ).ids


def build():
    src = ROOT / "lesson_rank_20261216_r1/pack01"
    pub = read(src / "public.jsonl")
    assert sha(src / "public.jsonl") == load(src / "manifest.json")["dev"]
    base = read(OLD / "uniform/generate/responses.jsonl")
    raw = read(ROOT / "gold_evidence_first/inputs_v1/dev_prompts.jsonl")
    import re

    bans = defaultdict(set)
    for r, z in zip(pub, raw, strict=True):
        assert z["sample_id"] == r["id"]
        q = extract(r["public"])[0]
        history = z["messages"][1]["content"].split("### CURRENT QUESTION")[0]
        prev = re.findall(r"(?m)^\[(\d+)\]\r?$", history)
        assert len(prev) == 199
        bans[q].update(int(x) // 10 for x in [*prev, q])
    rng = random.Random(42)
    pairs = {}
    for q, bad in sorted(bans.items()):
        options = sorted(
            set(range(10 ** (len(q) - 2), min(10 ** (len(q) - 1), 730))) - bad
        )
        high = str(rng.choice(options))
        a, b = rng.choice(
            [(a, b) for a in range(2, 8) for b in range(2, 8) if b - a >= 4]
        )
        pairs[q] = (high, a, b)
    tok = Tokenizer.from_file(
        ".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json"
    )

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    digits = [encode(str(i))[0] for i in range(10)]
    assert encode("0123456789") == digits
    rows = []
    for r, orig in zip(pub, base, strict=True):
        chat = r["public"]
        head, card, _ = fields(chat[1]["content"])
        q = extract(chat)[0]
        assert r["id"] == orig["id"] and prompt(tok, chat) == orig["prompt"]
        high, a, b = pairs[q]
        ids = []
        for d in [a, b]:
            text = chat[1]["content"].replace(
                "[" + q + "]", "[" + high + str(d) + "]", 1
            )
            x = [chat[0], {"role": "user", "content": text}]
            t = prompt(tok, x)
            assert len(t) == len(orig["prompt"])
            assert fields(text)[1] == card
            ids.append(t + encode(CUE + high))
        diff = [j for j, (x, y) in enumerate(zip(*ids, strict=True)) if x != y]
        assert len(diff) == 1 and [y[diff[0]] for y in ids] == [digits[a], digits[b]]
        records = card["可引用历史"]
        good = {v.splitlines()[0] for v in records if v.endswith("结果: 正确")} - {
            "[" + q + "]"
        }
        bad = {v.splitlines()[0] for v in records} - good - {"[" + q + "]"}
        rows.append(
            {
                "id": r["id"],
                "qid": q,
                "high": high,
                "a": a,
                "b": b,
                "diff": diff[0],
                "ids": ids,
                "has_good": bool(good),
                "mixed": bool(good and bad),
                "no_image": "question_" not in head,
            }
        )
    assert (
        len(rows) == 140 and len(pairs) == 92 and sum(r["mixed"] for r in rows) == 110
    )
    return rows, digits


def run(out):
    assert __debug__
    rows, digits = build()
    packet = out / "packet"
    packet.mkdir()
    write(packet / "inputs.jsonl", rows)
    files = {}
    for d in ARMS:
        assert load(d / "verified.json")["adapter"] == sha(
            d / "adapter/adapter_model.safetensors"
        )
        files[d.name] = {
            "folder": d.parent.name + "/" + d.name + "/adapter",
            "adapter": sha(d / "adapter/adapter_model.safetensors"),
            "config": sha(d / "adapter/adapter_config.json"),
        }
    cfg = {
        "arms": files,
        "digits": digits,
        "cue": CUE,
        "seed": 42,
        "n": 140,
        "inputs": sha(packet / "inputs.jsonl"),
    }
    (packet / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), "utf8"
    )
    with tarfile.open(ALIGN / "train.tgz") as tar:
        for k in [
            "pin/base_verification.json",
            "scripts/experiments/action_distillation/provenance.py",
        ]:
            (packet / Path(k).name).write_bytes(tar.extractfile(k).read())
    (packet / "forward.py").write_bytes(
        Path(__file__).with_name("forward.py").read_bytes()
    )
    hashes = {f.name: sha(f) for f in packet.iterdir()}
    assert len(hashes) == 5
    f = out / "files.sha"
    with f.open("x", encoding="ascii", newline="\n") as s:
        for k, v in hashes.items():
            print(v + "  " + k, file=s)
    with tarfile.open(out / "packet.tgz", "x:gz") as tar:
        tar.add(f, arcname=f.name)
        for k in hashes:
            tar.add(packet / k, arcname=k)
    (out / "packet.json").write_text(
        json.dumps({"sha256": sha(out / "packet.tgz"), "files": hashes}, indent=2),
        "utf8",
    )
    print(cfg)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
