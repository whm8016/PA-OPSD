"""Freeze normalized Chinese embeddings of the actual public inputs, responses and train targets."""

import json
import re
import sys
from pathlib import Path

import numpy as np

from ..harness.encode import MODEL
from ..lesson_rank.pack import ROOT, extract, fields, load, read, sha, write

PACK = ROOT / "lesson_rank_20261216_r1/pack01"


def clean(text):
    s = re.sub(r"question_\d+-image_\d+", "插图", text)
    s = re.sub(r"\[\s*\d+(?:\s*[,，、–—~-]\s*\d+)*\s*\]", "", s)
    return re.sub(r"[$*\s]+", "", s)


def body(t):
    return clean(t.split("\n时间:")[0].removeprefix("当前题\n"))


def prepare(row):
    head, card, end = fields(row["public"][1]["content"])
    q, s = extract(row["public"])
    assert s == end
    old = card["可引用历史"]
    rec = {
        "id": row["id"],
        "qid": q,
        "question": body(head),
        "strategy": s.splitlines()[1].split("：")[1],
        "texts": list(map(clean, row["texts"])),
    }
    for k, v in [("good", "正确"), ("bad", "错误")]:
        rec[k] = [body(t) for t in old if t.endswith("结果: " + v)]
    if "reference" in row:
        rec["target"] = clean(row["reference"])
    return rec


def run(out, probe):
    import torch
    from transformers import AutoModel, AutoTokenizer

    assert __debug__ and not torch.cuda.is_available()
    torch.set_num_threads(4)
    out.mkdir()
    meta = load(PACK / "manifest.json")
    assert (
        sha(PACK / "train.jsonl") == meta["train"]
        and sha(PACK / "public.jsonl") == meta["dev"]
    )
    train = read(PACK / "train.jsonl")
    dev = read(PACK / "public.jsonl")
    assert len(train) == 420 and len(dev) == 140
    rows = [prepare(r) for r in (train[:8] if probe else train + dev)]
    assert all(("target" in r) == (i < 420) for i, r in enumerate(rows))
    assert len({r["id"].split("||")[0] for r in rows}) == len(rows)
    assert not {r["qid"] for r in rows[:420]} & {r["qid"] for r in rows[420:]}
    write(out / "rows.jsonl", rows)
    texts = sorted(
        {
            s
            for r in rows
            for s in [
                r["question"],
                *r["good"],
                *r["bad"],
                *r["texts"],
                *([r["target"]] if "target" in r else []),
            ]
        },
        key=lambda v: (len(v), v),
    )
    assert not any(
        re.search(r"question_\d+-image_\d+|\n时间:|\[\d+\]", s) for s in texts
    )
    source = load(MODEL / "source.json")
    weight = next(
        s["lfs"]["sha256"]
        for s in source["siblings"]
        if s["rfilename"] == "model.safetensors"
    )
    assert sha(MODEL / "model.safetensors") == weight
    print(len(rows), len(texts), weight)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = (
        AutoModel.from_pretrained(MODEL, local_files_only=True, use_safetensors=True)
        .cpu()
        .eval()
        .requires_grad_(False)
    )
    ver = {
        p.name: sha(p)
        for p in MODEL.iterdir()
        if p.is_file() and p.suffix in (".json", ".txt")
    }

    def dump(k, v):
        (out / k).write_text(json.dumps(v, ensure_ascii=False, indent=2), "utf8")

    cfg = {
        "model": source["id"],
        "version": source["sha"],
        "weight": weight,
        "tokenizer": ver,
        "device": "cpu",
        "trunc": 512,
        "torch": torch.__version__,
        "probe": probe,
        "inputs": sha(PACK / "manifest.json"),
        "n": len(rows),
        "texts": len(texts),
        "code": sha(Path(__file__)),
        "judge": 0,
        "seed": 42,
        "updates": 0,
    }
    dump("config.json", cfg)
    dump("texts.json", texts)
    vecs = []
    sizes = []
    with torch.inference_mode():
        for i in range(0, len(texts), 24):
            t = texts[i : i + 24]
            sizes.extend(len(a) for a in tok(t, truncation=False)["input_ids"])
            batch = tok(
                t, padding=True, max_length=512, truncation=True, return_tensors="pt"
            )
            z = model(**batch).last_hidden_state[:, 0]
            vecs.append(torch.nn.functional.normalize(z, dim=-1).numpy())
            if i % 480 == 0:
                print(i, flush=True)
    dump("sizes.json", sizes)
    x = np.concatenate(vecs)
    assert len(x) == len(texts) and np.allclose(np.linalg.norm(x, axis=1), 1)
    np.save(out / "vectors.npy", x)
    dump("done.json", {p.name: sha(p) for p in out.iterdir() if p.is_file()})
    print("complete", x.shape, "truncated", sum(v > 512 for v in sizes))


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--probe" in sys.argv)
