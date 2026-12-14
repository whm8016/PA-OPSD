"""Paired AUC via per-student and per-question influence, with independent checks."""

import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from scripts.experiments.evidence_evolution.confirm import SEEDS
from scripts.experiments.evidence_evolution.learn import (
    Panel,
    digest,
    metric,
    save,
    scores,
)


def influence(p, s):
    y = p.label
    u = p.task
    a, b, count = metric(p, s)
    order = np.lexsort((s, u))
    ss = s[order]
    gg = u[order]
    start = np.r_[0, 1 + np.where((ss[1:] != ss[:-1]) | (gg[1:] != gg[:-1]))[0], len(y)]
    z = np.cumsum(np.r_[0, y[order]])[start]
    c = np.bincount(u, weights=y)
    f = np.bincount(u, weights=1 - y)
    wins = np.empty(len(y))
    lower = np.repeat(
        ((start - z)[1:] + (start - z)[:-1]) / 2, np.diff(start)
    ) - np.repeat(np.cumsum(f) - f, (c + f).astype(int))
    upper = np.cumsum(c)[gg] - np.repeat((z[1:] + z[:-1]) / 2, np.diff(start))
    wins[order] = np.where(y[order], lower, upper)
    assert np.isclose(wins @ y / count, a) and np.isclose(wins @ (1 - y) / count, a)
    row = (wins - a * np.where(y, f[u], c[u])) / count
    return a, b, row


def compare(p, ia, ib):
    # Each pair contributes once for each student and exactly once for its question.
    xx = np.mean(ia, axis=0) - np.mean(ib, axis=0)
    g = np.unique(p.idx[:, 0], return_inverse=True)[1].ravel()
    byu = np.bincount(g, weights=xx)
    byq = np.bincount(p.task, weights=xx) * 0.5
    return float(np.sqrt(byu @ byu + byq @ byq))


def score(src, o):
    meta = json.loads((src / "done.json").read_text())
    root = Path(meta["source"])
    small = meta["smoke"]
    hashes = json.loads((src / "lock.json").read_text())
    for file, h in hashes["inputs"].items():
        assert digest(root / file) == h
    p = Panel(root, "dev" if small else "test", 1800 if small else None)
    acc = {}
    inf = {}
    preds = {}

    def add(k, s, seed):
        a, b, z = influence(p, s)
        acc.setdefault(k, []).append([a, b])
        inf.setdefault(k, []).append(z)
        preds[f"{k}_{seed}"] = s

    for seed in [42] if small else SEEDS:
        actions = np.load(src / f"actions{seed}.npz")
        for k in actions.files:
            if k == "shuffled_y":
                continue
            j = actions[k].astype(int)
            assert ((0 <= j) & (j < 32)).all() and (
                np.diff(np.sort(j, axis=1)) > 0
            ).all()
            s = scores(p, j)[:, -1]
            if k == "shuffle":
                s = np.take_along_axis(actions["shuffled_y"] - p.p, j, 1).sum(1)
            add(k, s, seed)
    add("full", (p.values - p.p).sum(1), 42)
    a = np.array(acc["branch3"])[:, 0]
    results = {}
    for name, t in acc.items():
        b = np.array(t)
        delta = (a - b[:, 0]) * 100
        se = 100 * compare(p, inf["branch3"], inf[name])
        diff = float(delta.mean())
        results[name] = {
            "mean": list(b.mean(0)),
            "seeds": t,
            "delta": diff,
            "low": diff - 1.96 * se,
            "high": diff + 1.96 * se,
            "range": [float(min(delta)), float(max(delta))],
        }
        print(
            name,
            *[
                round(i, 4)
                for i in [
                    100 * b[:, 0].mean(),
                    100 * b[:, 1].mean(),
                    diff,
                    diff - 1.96 * se,
                    diff + 1.96 * se,
                ]
            ],
        )
    for tag in ("initial", "final"):
        arr = np.load(src / f"flip_{tag}.npz")
        save(
            o / f"flip_{tag}.json",
            {
                k: {
                    "changed": (arr[k] > 1e-10).sum(0).tolist(),
                    "mean": arr[k].mean(0).tolist(),
                    "n": p.n,
                }
                for k in arr.files
                if k != "columns"
            },
        )
    save(o / "summary.json", results)
    np.savez_compressed(o / "scores.npz", idx=p.idx, **preds)
    n = np.bincount(p.task)
    m = np.bincount(p.task, weights=p.label)
    save(
        o / "done.json",
        {
            "code": digest(Path(__file__)),
            "src": str(src),
            "rows": p.n,
            "users": len(np.unique(p.idx[:, 0])),
            "questions": len(n),
            "both": int(((m > 0) & (m < n)).sum()),
            "pairs": int(m @ (n - m)),
        },
    )


if __name__ == "__main__":
    src, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            score(src, out)
        except Exception:
            traceback.print_exc(file=f)
            raise
