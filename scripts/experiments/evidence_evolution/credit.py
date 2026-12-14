"""Learn diagnostic strength by item, with held-out students for replay."""

import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from scripts.experiments.evidence_evolution.learn import (
    Panel,
    digest,
    metric,
    save,
    scores,
)


def stat(p, mask, mode, choices=None, prior=30):
    z = p.values - p.p
    task = p.task
    x = p.label.astype(float)
    total = np.bincount(task, weights=mask * x)
    count = np.bincount(task, weights=mask * 1.0)
    y = (x * count[task] - total[task]) / np.maximum(count[task] - 1, 1)
    if mode == "uncentered":
        y = x - x[mask].mean()
    if mode == "rest":
        r = (z.sum(1, keepdims=True) - z) / 31
    else:
        if choices is not None:
            u = scores(p, choices)[:, -1]
            u -= np.bincount(task, weights=u * mask)[task] / np.maximum(count[task], 1)
            y -= 0.065 * u
        r = y[:, None]
    # Normalize duplicate opportunities per student and evidence item.
    pairs = p.idx[:, 0, None] * 100000 + p.q
    key, ix, n = np.unique(pairs[mask], return_inverse=True, return_counts=True)
    ix = ix.ravel()
    j = (key % 100000).astype(int)

    def avg(x):
        return np.bincount(ix, weights=x[mask].ravel()) / n

    w = avg(z * r)
    v = avg(z**2)
    support = np.bincount(j, minlength=20000)
    value = np.bincount(j, weights=w, minlength=20000)
    var = np.bincount(j, weights=v, minlength=20000)
    credit = value / np.sqrt((var + prior * 0.20) * (support + prior))
    return credit, support


def policy(p, credit, base=0.006, adaptive=0.0, recency=0.0):
    state = p.view()
    merit = credit[p.q] + base * p.ent + recency * p.rank
    for i in range(4):
        score = (
            merit
            if not adaptive
            else merit + adaptive * state.s[:, None] * (0.65 - p.p)
        )
        state.observe(state.choose(score))
    return np.array(state.choices).T


def explore(root, o):
    p = Panel(root, "fit")
    d = Panel(root, "dev")
    results = {}
    archive = {}
    for name in ("rest", "future", "uncentered"):
        for prior in (10, 60):
            m, s = stat(p, np.ones(p.n, dtype=bool), name, None, prior)
            archive[name + str(prior)] = m
            print(name, prior, np.percentile(m[s > 15], [5, 50, 95]))
            for b in [0, 0.01, 0.03]:
                c = policy(d, m, b)
                k = f"{name}-{prior}-{b}"
                results[k] = metric(d, scores(d, c)[:, -1])
                archive[k] = c
                print(k, results[k], flush=True)
    for a in (0, 0.02, -0.02):
        m = archive["rest60"] + archive["future60"] * 0.5
        c = policy(d, m, 0.01, a)
        k = f"both{a}"
        archive[k] = c
        results[k] = metric(d, scores(d, c)[:, -1])
        print(k, results[k], flush=True)
    np.savez_compressed(o / "archive.npz", **archive)
    save(o / "results.json", results)
    save(o / "done.json", {"input": str(root), "code": digest(Path(__file__))})


if __name__ == "__main__":
    o = Path(sys.argv[2])
    o.mkdir(exist_ok=False, parents=True)
    with (o / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            explore(Path(sys.argv[1]), o)
        except Exception:
            traceback.print_exc(file=f)
            raise
