"""Grouped tuning only on train420. Separate model checkpoint from public inference."""

import json
import sys
from pathlib import Path

import numpy as np

from . import predict
from .encode import PACK, load, read, sha, write
from .predict import kernel, pick, solve, tensors, values

LAMBDAS = [0.03, 0.3, 3.0]
ALPHA = [0.5, 1.0, 2.0, 4.0]


def load_data(d):
    assert __debug__
    for k, v in load(d / "done.json").items():
        assert v == sha(d / k)
    cfg = load(d / "config.json")
    assert (
        not cfg["probe"]
        and cfg["inputs"] == sha(PACK / "manifest.json")
        and cfg["n"] == 560
    )
    lookup = dict(zip(load(d / "texts.json"), np.load(d / "vectors.npy"), strict=True))
    rows = read(d / "rows.jsonl")
    assert all(("target" in r) == (i < 420) for i, r in enumerate(rows))
    return rows, lookup


def run(d, out):
    rows, lookup = load_data(d)
    rows = rows[:420]
    out.mkdir()
    rng = np.random.default_rng(42)
    q = np.array([r["qid"] for r in rows])
    assert len(np.unique(q)) == 112
    groups = np.array_split(rng.permutation(np.unique(q)), 5)
    ref = np.array([lookup[r["target"]] for r in rows], float)
    x = tensors(rows, lookup)
    drafts, mean = x[:2]
    allix = np.arange(len(q))
    target = ref - mean
    ranks = values(drafts, ref)
    records = [
        {"id": r["id"], "qid": r["qid"], "ref": z.tolist(), "p": {}}
        for r, z in zip(rows, ranks, strict=True)
    ]
    for j, g in enumerate(groups):
        b = allix[np.isin(q, g)]
        a = allix[~np.isin(q, g)]
        assert set(q[a]).isdisjoint(q[b])
        ids = [drafts[i] for i in b]

        def remember(name, vec, b=b, ids=ids, j=j):
            index = pick(values(ids, vec))
            for i, k in zip(b, index, strict=True):
                records[i]["fold"] = j
                records[i]["p"][name] = int(k)

        remember("consensus", mean[b])
        remember("current", x[2][b])
        K = kernel(x, a, a)
        cross = kernel(x, a, b)
        for reg in LAMBDAS:
            W = solve(K, target[a], reg)
            diff = cross @ W
            for alpha in ALPHA:
                remember(f"{reg}_{alpha}", mean[b] + alpha * diff)
    scores = {
        k: float(np.mean([r["ref"][r["p"][k]] - np.mean(r["ref"]) for r in records]))
        for k in records[0]["p"]
    }
    best = max((k for k in scores if "_" in k), key=scores.get)
    reg, alpha = map(float, best.split("_"))
    # Fit three directions. In the shuffle control, remove the student-to-direction association.
    permutation = rng.permutation(allix)
    mats = {}
    audits = {}
    for name in ["main", "question", "shuffle"]:
        K = kernel(x, allix, allix, name == "question")
        t = target[permutation] if name == "shuffle" else target
        W = solve(K, t, reg)

        def objective(v, K=K, t=t):
            d = K @ v - t
            return (
                0.5 * ((d * d).sum() + reg * (v * (K @ v)).sum()),
                K @ (d + reg * v),
            )

        z = np.zeros_like(W)
        loss, grad = objective(z)
        u = grad / np.linalg.norm(grad)
        approx = (objective(u * 1e-5)[0] - objective(-u * 1e-5)[0]) / 2e-5
        assert abs(approx - np.linalg.norm(grad)) < 1e-6
        end, res = objective(W)
        assert end < loss and np.linalg.norm(res) < 1e-7
        audits[name] = {
            "loss0": float(loss),
            "loss": float(end),
            "grad0": float(np.linalg.norm(grad)),
            "grad": float(np.linalg.norm(res)),
            "step_norm": float(np.linalg.norm(W)),
        }
        mats[name] = W
    np.savez_compressed(out / "weights.npz", **mats)
    write(out / "oof.jsonl", records)
    info = {
        "folds": [a.tolist() for a in groups],
        "shuffle": permutation.tolist(),
        "best": best,
        "scores": scores,
        "optimization": audits,
        "reg": reg,
        "alpha": alpha,
        "seed": 42,
        "data": sha(d / "done.json"),
        "fit": sha(Path(__file__)),
        "code": sha(Path(predict.__file__)),
        "weights": sha(out / "weights.npz"),
    }
    (out / "model.json").write_text(json.dumps(info, indent=2), "utf8")
    print(scores, best, audits["main"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
