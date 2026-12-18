"""Estimate the transfer/steps boundary with frozen text and matched success/failure."""

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .encode import body
from .experiment import (
    data,
    dump,
    inputs,
    lines,
    packet,
    packet_dir,
    root,
    start,
    summary,
)
from .selective import T, parent

P = "Procedural Error"
emb = root / "harness_embedding_20261216_r1"


def vectorize(r, c, h, bank):
    x = bank[body(c)]
    group = [a for a in r["pool"] if a["x"][3] or a["pos"] in r["base"]["bm25"]]
    z = []
    stats = []
    sims = []
    for ok in [1, 0]:
        b = [a for a in group if a["x"][4] == ok]
        y = np.array([bank[body(h[a["pos"] - 1])] for a in b]).reshape(-1, len(x))
        scores = y @ x
        sims.extend((float(s), a["pos"]) for s, a in zip(scores, b, strict=True))
        if len(b):
            attn = np.exp((scores - scores.max()) * 16)
            z.append(x - attn @ y / attn.sum())
            stats.extend(
                [scores.max(), scores.mean(), scores.std(), float(scores.max() > 0.85)]
            )
        else:
            z.append(np.zeros_like(x))
            stats.extend([0] * 4)
    sim_by_pos = {j: s for s, j in sims}
    rank = [i for _, i in sorted(sims, reverse=True)[:3]]
    return (
        x,
        z[0],
        z[1],
        np.array([*stats, *np.subtract(stats[:4], stats[4:])]),
        rank,
        sim_by_pos,
    )


def build(U, fit):
    q, good, bad, s = (
        np.array([a[0] for a in U]),
        np.array([a[1] for a in U]),
        np.array([a[2] for a in U]),
        np.array([a[3] for a in U]),
    )

    def scaled(a):
        z = a - a[fit].mean(axis=0)
        return z / np.sqrt((z[fit] ** 2).sum(axis=1).mean() + 1e-8)

    q = scaled(q)
    return {
        "question": q,
        "success": np.c_[q, scaled(good) * 0.7],
        "contrast": np.c_[q, scaled(good) * 0.7, scaled(bad) * 0.7, scaled(s) * 0.4],
    }


def predict(y, fit, test, U):
    ids = np.array([j for j in fit if y[j] in (P, T)])
    result = {}
    for k, a in build(U, ids).items():
        clf = LogisticRegression(C=3, class_weight="balanced", max_iter=500).fit(
            a[ids], y[ids]
        )
        assert clf.classes_.tolist() == [P, T]
        result[k] = clf.decision_function(a[test])
    result["ensemble"] = np.mean(list(result.values()), axis=0)
    return result


def override(old, score, margin):
    return np.where(
        np.isin(old, [P, T]) & (abs(score) > margin), np.where(score > 0, T, P), old
    )


def run(out):
    R, raw = inputs()
    config = data.read_json(parent / "config.json")
    assert data.read_json(emb / "config.json")["ids"] == config["ids"]
    pack = data.read_jsonl(packet_dir / "train.jsonl")[:420]
    assert [r["id"] for r in pack] == config["ids"][:420]
    old = np.array([r["prediction"] for r in pack] + [r["prefix"] for r in R[420:]])
    y = np.array([data.assistant_target(p)["diagnosis"] for p in raw[:420]])
    V = np.load(emb / "embedding.npy")
    bank = dict(zip(data.read_json(emb / "texts.json"), V, strict=True))
    U = [
        vectorize(r, *packet.tb.cc.unpack(p), bank) for r, p in zip(R, raw, strict=True)
    ]
    dump(
        out / "config.json",
        {
            "ids": config["ids"],
            "embedding": data.digest(emb / "embedding.npy"),
            "code": data.digest(Path(__file__)),
            "folds": config["folds"],
            "C": 3,
            "selection": "OOF Macro-F1, no loss of hits or transfer vs OOF",
            "seed": 42,
        },
    )
    scores = {}
    for q in config["folds"]["folds"]:
        for name, z in predict(y, q["fit"], q["held"], U).items():
            scores.setdefault(name, np.zeros(420))[q["held"]] = z
    prior = summary(y.tolist(), old[:420].tolist())
    search = []
    for name, v in scores.items():
        for threshold in [0, 0.15, 0.3, 0.6, 1.0, 1.5, 100.0]:
            pred = override(old[:420], v, threshold)
            s = summary(y.tolist(), pred.tolist())
            search.append(
                {
                    "view": name,
                    "margin": threshold,
                    "macro": s["macro_f1"],
                    "hits": s["correct"],
                    "transfer": s["classes"][T]["correct"],
                }
            )
    best = max(
        [
            m
            for m in search
            if m["hits"] >= prior["correct"]
            and m["transfer"] >= prior["classes"][T]["correct"]
        ],
        key=lambda m: (m["macro"], m["hits"]),
    )
    dump(out / "selection.json", {"prior": prior, "grid": search, "best": best})
    print("OOF", best, flush=True)
    lines(
        out / "oof.jsonl",
        [
            {"id": r["id"], "gold": g, "old": p, "score": s}
            for r, g, p, s in zip(
                R[:420], y, old[:420], scores[best["view"]], strict=True
            )
        ],
    )
    test = predict(y, np.arange(420), np.arange(420, 700), U)
    preds = data.read_jsonl(parent / "blind.jsonl")
    for i, row in enumerate(preds):
        row["diag"] = {"old": old[i + 420]}
        row["ranks"]["semantic"] = U[i + 420][4]
        row["scores"] = {k: float(v[i]) for k, v in test.items()}
    for k, v in test.items():
        for p, z in zip(preds, override(old[420:], v, best["margin"]), strict=True):
            p["diag"][k] = z
            if k == best["view"]:
                p["diag"]["chosen"] = z
    lines(out / "blind.jsonl", preds)
    for r, g in zip(preds, data.read_jsonl(parent / "paired.jsonl"), strict=True):
        assert r["id"] == g["id"]
        r.update({k: g[k] for k in ["gold", "reason", "content"]})
    lines(out / "paired.jsonl", preds)
    from .experiment import evaluate

    results = {
        k: evaluate(v) for k, v in [("stage", preds[:140]), ("dev", preds[140:])]
    }
    dump(out / "summary.json", results)
    for k, m in results.items():
        print(
            k,
            {
                n: (s["correct"], round(s["macro_f1"], 4), s["classes"][T]["correct"])
                for n, s in m["diagnosis"].items()
            },
            "semantic",
            [m[v]["hits"]["semantic"] for v in ["reason", "content"]],
        )


if __name__ == "__main__":
    start(run)
