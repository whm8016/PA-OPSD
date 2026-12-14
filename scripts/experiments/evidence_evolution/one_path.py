"""Unbiased one-branch targets conditional on the incumbent. One random cut per row."""

import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from scripts.experiments.evidence_evolution.branch import Policy, compute, crossfit
from scripts.experiments.evidence_evolution.confirm import SEEDS, load
from scripts.experiments.evidence_evolution.learn import Panel, digest, save, scores
from scripts.experiments.evidence_evolution.replay import Cache


def suffix(a, z, j, i, rows):
    """Use only the shared prefix, then block its next action."""
    if len(rows) == 0:
        return np.empty(0)
    k = j.shape[1]
    used = np.zeros((len(rows), z.shape[1]), dtype=bool)
    used[np.arange(len(rows))[:, None], j[rows, : i + 1]] = True
    s = z[rows[:, None], j[rows, :i]].sum(1)
    offset = a.offset[rows]
    q = a.difficulty[rows]
    for t in range(i, k):
        v = q + s[:, None] / (0.6 + 0.18 * t)
        action = np.where(
            used, -np.inf, offset + a.scale / np.cosh(0.5 * v) ** 2
        ).argmax(1)
        used[np.arange(len(rows)), action] = True
        s += z[rows, action]
    return s / k


def control(z, j, s, kind):
    if kind == "zero":
        return np.zeros(j.shape)
    return (s[:, None] * j.shape[1] - np.take_along_axis(z, j, 1)) / (j.shape[1] - 1)


def one(a, z, k, seed, kind="delete", probs=None):
    rng = np.random.default_rng(seed)
    j, s = a.walk(z, k)
    n = len(z)
    if probs is None:
        probs = np.ones(k) / k
    cut = rng.choice(k, n, p=probs)
    prior = control(z, j, s, kind)
    target = np.broadcast_to(s[:, None], z.shape).copy()
    np.put_along_axis(target, j, prior, axis=1)
    corrections = np.zeros(k)
    for i in range(k):
        rows = np.where(cut == i)[0]
        b = suffix(a, z, j, i, rows)
        delta = b - prior[rows, i]
        target[rows, j[rows, i]] += delta / probs[i]
        if len(rows):
            corrections[i] = np.mean((z[rows, j[rows, i]] * delta) ** 2)
    return target, cut, corrections


def variance(p, w, o):
    z = p.values - p.p
    a = Policy(p, w)
    stats = {}
    arrays = {}
    for k in (4, 8, 16):
        j, s = a.walk(z, k)
        exact = np.stack([suffix(a, z, j, i, p.rows) for i in range(k)], 1)
        key = p.rows[:, None], j
        if k == 4:
            np.testing.assert_allclose(exact, a.target(z, "branch")[0][key], atol=1e-12)
        else:
            for t in (0, k // 2, k - 1):
                np.testing.assert_allclose(
                    exact[:, t], a.walk(z, k, j[:, t])[1], atol=1e-12
                )
        arrays[f"target{k}"] = exact
        arrays[f"actions{k}"] = j
        acc = {}
        for kind in ["zero", "delete"]:
            cv = control(z, j, s, kind)
            d = (exact - cv) * z[key]
            # Exact sum across K possible draws; diagnostic is per-window vector credit.
            mean = np.zeros_like(exact)
            for i in range(k):
                est = cv.copy()
                est[:, i] += k * (exact[:, i] - cv[:, i])
                mean += est / k
            err = float(np.max(abs(mean - exact)))
            assert err < 1e-12
            acc[kind] = float((d * d).sum(1).mean() * (k - 1))
            acc[kind + "_bias_max"] = err
        acc["ratio"] = acc["delete"] / acc["zero"]
        acc["full_decisions"] = k + k * (k + 1) / 2
        acc["one_expected"] = k + (k + 1) / 2
        stats[k] = acc
    save(o / "variance.json", stats)
    np.savez_compressed(o / "audit.npz", **arrays)


def experiment(src, o, small):
    root = Path(json.loads((src / "done.json").read_text())["source"])
    p = load(root, "fit", 2500 if small else None)
    d = load(root, "dev" if small else "test", 1800 if small else None)
    w = np.load(src / "credits42.npz")["branch"][-1]
    variance(load(root, "fit", 2048), w, o)
    for seed in [42] if small else SEEDS:
        stats = {}
        raw = {}
        prior = np.ones(4) / 4
        for i, fold in enumerate(crossfit(p, seed)):
            c = Cache(fold)
            for name in ("zero", "delete", "allocate"):
                previous = stats.get(name, (0, 0, 0, None))
                a = Policy(fold, previous[-1])
                probs = prior if name == "allocate" else np.ones(4) / 4
                r, cut, mse = one(a, c.z, 4, seed + 10007 * i, name, probs)
                x = c.sum(c.z * r) + previous[0]
                v = c.v + previous[1]
                n = c.n + previous[2]
                weight = compute(x, v, n, 40)
                stats[name] = (x, v, n, weight)
                raw[name + str(i) + "w"] = weight
                raw[name + str(i) + "prob"] = probs
                raw[name + str(i) + "cut"] = cut.astype(np.int8)
                if name == "allocate":
                    prior = np.sqrt(mse + 1.0e-8)
                    prior = 0.9 * prior / prior.sum() + 0.1 / 4
        for name, (*_, weight) in stats.items():
            j, _ = Policy(d, weight).walk(d.values - d.p, 4)
            raw[name] = j.astype(np.int8)
            raw[name + "_score"] = scores(d, j)[:, -1]
        np.savez_compressed(o / f"run{seed}.npz", **raw)
        print(seed, flush=True)
    d = Panel(root, "dev" if small else "test", 1800 if small else None)
    from scripts.experiments.evidence_evolution.score import compare, influence

    results = {}
    for name in ["zero", "delete", "allocate"]:
        xx = []
        for seed in [42] if small else SEEDS:
            z = np.load(o / f"run{seed}.npz")
            xx.append(influence(d, z[name + "_score"]))
        a, b, rows = zip(*xx)
        row = {"auc": list(a), "mean": float(np.mean(a)), "macro": float(np.mean(b))}
        if not small:
            ref = [
                influence(
                    d, scores(d, np.load(src / f"actions{seed}.npz")["branch3"])[:, -1]
                )
                for seed in SEEDS
            ]
            other, _, s = zip(*ref)
            se = 100 * compare(d, rows, s)
            delta = float((np.mean(a) - np.mean(other)) * 100)
            row.update(delta=delta, ci=[delta - 1.96 * se, delta + 1.96 * se])
        results[name] = row
        print(name, row)
    save(o / "summary.json", results)
    save(
        o / "done.json",
        {"input": str(src), "code": digest(Path(__file__)), "smoke": small},
    )


if __name__ == "__main__":
    src, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            experiment(src, out, "smoke" in sys.argv)
        except Exception:
            traceback.print_exc(file=f)
            raise
