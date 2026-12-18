"""Fit on train only, using a regularized Bradley-Terry likelihood."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .features import equations, panel, utility
from .pack import extract, load, read, sha, write


def fit(x, y):
    scale = x.std(axis=0)
    scale[scale < 1e-7] = 1
    a = x / scale * np.sign(y[:, None])
    weight = np.abs(y) / np.abs(y).sum()

    def obj(w):
        margin = a @ w
        return float(weight @ np.logaddexp(0, -margin) + 0.005 * (w @ w)), 0.01 * w - (
            weight * expit(-margin)
        ) @ a

    w = np.zeros(a.shape[1])
    loss, g = obj(w)
    d = g / np.linalg.norm(g)
    assert abs((obj(w + d * 1e-5)[0] - obj(w - d * 1e-5)[0]) / 2e-5 - g @ d) < 1e-7
    sol = minimize(
        obj, w, jac=True, method="L-BFGS-B", options={"gtol": 1e-8, "ftol": 1e-12}
    )
    assert sol.success and sol.fun < loss and np.linalg.norm(sol.jac) < 1e-5
    audit = {
        "start": loss,
        "end": float(sol.fun),
        "steps": sol.nit,
        "initial_grad": float(np.linalg.norm(g)),
        "final_grad": float(np.linalg.norm(sol.jac)),
        "update_norm": float(np.linalg.norm(sol.x)),
    }
    return sol.x / scale, audit


def run(p, out, smoke):
    assert __debug__ and sha(p / "train.jsonl") == load(p / "manifest.json")["train"]
    out.mkdir()
    rows = read(p / "train.jsonl")[: 8 if smoke else None]
    rng = np.random.default_rng(42)
    data = []
    pairs = []
    raw = []
    for r in rows:
        pub = r["public"]
        items = list(panel(pub, r["texts"]))
        values = [utility(pub, t, r["reference"]) for t in r["texts"]]
        control = rng.permutation(values)
        q = extract(pub)[0]
        raw.append(
            {
                "id": r["id"],
                "qid": q,
                "items": items,
                "utility": values,
                "ref_eq": list(equations(r["reference"])),
            }
        )
        for i, j in combinations(range(len(items)), 2):
            left, right = items[i]["x"], items[j]["x"]
            assert list(left) == list(right)
            data.append([left[k] - right[k] for k in left])
            pairs.append((q, values[i] - values[j], control[i] - control[j]))
    keys = list(raw[0]["items"][0]["x"])
    write(out / "features.jsonl", raw)
    x = np.asarray(data, float)
    q, y, ctl = map(np.asarray, zip(*pairs, strict=True))
    qp = rng.permutation(np.unique(q))
    models = {}
    for name in ("rank", "shuffle", "nohist", "length"):
        mask = np.array(
            [
                {
                    "rank": True,
                    "shuffle": True,
                    "nohist": not k.startswith("hist_"),
                    "length": k == "size",
                }[name]
                for k in keys
            ]
        )
        a = x[:, mask]
        b = ctl if name == "shuffle" else y
        weights, audit = fit(a, b)
        coeff = dict(zip(np.array(keys)[mask].tolist(), weights.tolist(), strict=True))
        assert np.allclose(a @ weights, x @ np.array([coeff.get(k, 0) for k in keys]))
        if not smoke:
            pred = np.zeros_like(y)
            for fold in np.array_split(qp, 5):
                test = np.isin(q, fold)
                w, _ = fit(a[~test], b[~test])
                pred[test] = a[test] @ w
            audit["cv_pair_acc"] = float(np.mean((1 + np.sign(pred * y)[y != 0]) / 2))
            audit["cv_weighted"] = float(
                np.average((1 + np.sign(pred * y)) / 2, weights=abs(y))
            )
        print(name, audit, flush=True)
        models[name] = {"weights": coeff, "audit": audit}
    obj = {
        "models": models,
        "train": sha(p / "train.jsonl"),
        "n": len(rows),
        "pairs": len(pairs),
        "non_tied": int(sum(y != 0)),
        "seed": 42,
        "l2": 0.01,
    }
    (out / "model.json").write_text(json.dumps(obj, indent=2, allow_nan=False), "utf8")
    assert obj == load(out / "model.json")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), "--smoke" in sys.argv)
