"""Freeze inference on two more archived generation pools, before looking up their grades."""

from pathlib import Path
import sys
import numpy as np
from .policy import (
    ROOT,
    SEEDS,
    OLD,
    sha,
    load,
    dump,
    read,
    write,
    load_all,
    targets,
    evidence,
    choice,
    fit,
)
from .placebo import permuted
from ..study_cards.tutor_vector.encode import prepare, MODEL

BR = "bridge_opd_20261213_r3/"
MAT = "matched420_bupt_20261215_r1/"
PL = "plan_a_55053_20261215_r1/"
POOLS = {
    "six": [BR + k for k in ("fixed", "online", "repeat")]
    + [MAT + "neutral420", MAT + "sft420", "warm420_bupt_20261215_r1/neutral420"],
    "four": [PL + k for k in ("epi420", "grpo", "sft", "vanilla")],
}


def recover(root, raw, emb, L):
    data = [evidence(r, z, L) for r, z in zip(raw, emb, strict=True)]
    targets(data[:420], emb[:420], L)
    weights = {}
    for seed in SEEDS:
        for k in ["train02", "match01"]:
            for f, s in load(root / k / "lock.json").items():
                assert sha(Path(f)) == s
            with np.load(root / k / (str(seed) + ".npz")) as ws:
                weights.update({str(seed) + "_" + a: ws[a] for a in ws.files})
    for f, s in load(root / "null02/lock.json").items():
        assert sha(Path(f)) == s
    for rec in read(root / "null02/null.jsonl"):
        if rec["kind"] != "wide":
            continue
        tr = permuted(data[:420], "preference", rec["seed"])
        for name in ("live", "fixed"):
            pairs = sum([r["pairs"] for r in rec[name]], [])
            w, _ = fit(tr, pairs)
            assert [choice(r, w) for r in data[420:]] == rec[name + "_pick"]
            weights["null" + str(rec["seed"]) + "_" + name] = w
    assert len(weights) == 5 * (18 + 7) + 40
    return weights


def load_public(pub):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(
        ".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json"
    )
    base = read(ROOT / "grounded_opd_bupt_20261215_r1/uniform/generate/responses.jsonl")
    paths = {}
    data = {}
    for key, names in POOLS.items():
        items = [dict(id=r["id"], public=r["public"], texts=[]) for r in pub]
        for name in names:
            d = ROOT / name / "generate"
            cfg = load(d / "config.json")
            f = d / "responses.jsonl"
            assert cfg["base_revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
            assert cfg["greedy"] and cfg["max_new_tokens"] == 192
            paths[name] = dict(
                response=sha(f),
                config=sha(d / "config.json"),
                batch=cfg.get("batch_size"),
            )
            for r, b, o, s in zip(items, base, read(f), pub, strict=True):
                assert (
                    r["id"] == o["id"] == b["id"]
                    and b["prompt"] == o["prompt"]
                    and b["prediction"] == o["prediction"]
                )
                assert (
                    tok.decode(o["tokens"], skip_special_tokens=True) == o["content"]
                    and len(o["tokens"]) <= 192
                )
                assert o["content"] not in s["texts"]
                r["texts"].append(o["content"])
        data[key] = items
    return paths, data


def encode(out, bodies, L):
    import torch
    from transformers import AutoTokenizer, AutoModel

    torch.set_num_threads(4)
    assert not torch.cuda.is_available()
    cfg = load(OLD / "encode01/config.json")
    assert sha(MODEL / "model.safetensors") == cfg["weight"]
    for k, v in cfg["tokenizer"].items():
        assert sha(MODEL / k) == v
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = (
        AutoModel.from_pretrained(MODEL, local_files_only=True, use_safetensors=True)
        .cpu()
        .eval()
        .requires_grad_(False)
    )
    texts = sorted(
        {t for pool in bodies.values() for r in pool for t in r["texts"]},
        key=lambda t: (len(t), t),
    )
    sizes = [len(s) for s in tok(texts, truncation=False)["input_ids"]]
    v = []
    with torch.inference_mode():
        for i in range(0, len(texts), 24):
            z = tok(
                texts[i : i + 24],
                padding=True,
                max_length=512,
                truncation=True,
                return_tensors="pt",
            )
            y = model(**z).last_hidden_state[:, 0]
            v.append(torch.nn.functional.normalize(y, dim=-1).numpy())
            if i % 240 == 0:
                print(i, len(texts), flush=True)
    vec = np.concatenate(v)
    assert np.allclose(np.linalg.norm(vec, axis=1), 1)
    dump(
        out / "encoder.json",
        dict(
            texts=texts,
            sizes=sizes,
            weight=cfg["weight"],
            truncated=sum(s > 512 for s in sizes),
        ),
    )
    np.save(out / "vectors.npy", vec)
    lookup = dict(zip(texts, vec, strict=True))
    assert all(np.max(abs(y - L[t])) < 2e-5 for t, y in lookup.items() if t in L)
    return {**L, **lookup}


def run(out):
    out.mkdir()
    root = out.parent
    raw, emb, L = load_all()
    paths, pools = load_public(raw[420:])
    dump(out / "source.json", paths)
    ws = recover(root, raw, emb, L)
    np.savez(out / "weights.npz", **ws)
    print("loaded", len(ws), flush=True)
    bodies = {k: [prepare(r) for r in rows] for k, rows in pools.items()}
    L = encode(out, bodies, L)
    for k, rows in pools.items():
        rec = []
        for r, z in zip(rows, bodies[k], strict=True):
            item = evidence(r, z, L)
            picks = {a: choice(item, w) for a, w in ws.items()}
            rec.append(
                dict(
                    id=r["id"],
                    q=item["q"],
                    pick=picks,
                    risk=item["risk"],
                    backed=item["backed"],
                    text=r["texts"],
                )
            )
        write(out / (k + ".jsonl"), rec)
    dump(
        out / "lock.json",
        {
            str(p): sha(p)
            for p in [Path(__file__), root / "转移约定.md", *out.iterdir()]
        },
    )
    print("frozen")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
