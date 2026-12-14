"""Counterfactual replay of adaptive evidence policies; no target labels in updates."""

import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy.special import logit

from scripts.experiments.evidence_evolution.learn import (
    Panel,
    digest,
    metric,
    save,
    scores,
)
from scripts.experiments.evidence_evolution.replay import Cache, teacher

K = 4


class Policy:
    def __init__(self, p, credit=None, scale=0.055):
        self.p = p
        self.offset = np.zeros_like(p.p) if credit is None else credit[p.q]
        self.difficulty = logit(np.clip(p.p, 0.01, 0.99))
        self.scale = scale

    def walk(self, z, limit, block=None, prefix=None):
        # The only outcome read is z[rows,j], after j is chosen.
        s = np.zeros(len(z))
        used = np.zeros(z.shape, dtype=bool)
        ii = np.arange(len(s))
        if block is not None:
            used[ii, block] = True
        seq = []
        for step in range(limit):
            if prefix is not None and step < prefix.shape[1]:
                j = prefix[:, step]
            else:
                v = self.difficulty + s[:, None] / (0.6 + 0.18 * step)
                information = 1 / np.cosh(0.5 * v) ** 2
                j = np.where(
                    used, -np.inf, self.offset + self.scale * information
                ).argmax(1)
            assert not used[ii, j].any()
            s += z[ii, j]
            used[ii, j] = True
            seq.append(j)
        return np.stack(seq, 1), s / limit

    def target(self, z, variant):
        js, _s = self.walk(z, K + 1)
        j = js[:, :K]
        if variant == "rest":
            return (z.sum(1, keepdims=True) - z) / (z.shape[1] - 1), j
        if variant == "delete":
            r = teacher(z, js, K, False)
            out = np.broadcast_to(r, z.shape).copy()
            np.put_along_axis(
                out, j, (K * r - np.take_along_axis(z, j, 1)) / (K - 1), 1
            )
            return out, j
        if variant in ("naive", "replace"):
            return np.broadcast_to(teacher(z, js, K, variant == "replace"), z.shape), j
        assert variant == "branch"
        base = teacher(z, js, K, False)
        out = np.broadcast_to(base, z.shape).copy()
        for i in range(K):
            _, value = self.walk(z, K, j[:, i], j[:, :i])
            out[self.p.rows, j[:, i]] = value
        return out, j


def crossfit(p, seed):
    uid, rev = np.unique(p.idx[:, 0], return_inverse=True)
    part = (np.random.default_rng(seed).permutation(len(uid)) % 3)[rev.reshape(-1)]
    from copy import copy

    for i in range(3):
        fold = copy(p)
        for k, v in vars(p).items():
            if isinstance(v, np.ndarray):
                setattr(fold, k, v[part == i])
        fold.n = len(fold.idx)
        fold.rows = np.arange(fold.n)
        yield fold


def update(c, w, method, scale):
    agent = Policy(c.p, w, scale)
    r, j = agent.target(c.z, method)
    x = c.sum(c.z * r)
    return x, c.v, c.n, j


def compute(x, v, n, prior):
    return x / np.sqrt((v + prior * 0.2) * (n + prior))


def train(
    p,
    seed=42,
    scale=0.055,
    prior=40,
    variants=("branch", "naive", "replace", "delete", "rest", "static"),
):
    stats = {}
    models = {}
    log = {}
    for n, fold in enumerate(crossfit(p, seed)):
        c = Cache(fold)
        for name in variants:
            old = models.get(name, [None])[-1]
            method = name
            if name == "static":
                method = "branch"
            x, v, count, _j = update(
                c, None if name == "static" else old, method, scale
            )
            a, b, d = stats.get(name, (0, 0, 0))
            stats[name] = x + a, v + b, count + d
            w = compute(*stats[name], prior)
            models.setdefault(name, []).append(w)
            log[f"{name}{n}"] = {
                "rows": fold.n,
                "n_users": len(np.unique(fold.idx[:, 0])),
                "delta": float(np.linalg.norm(w if old is None else w - old)),
                "grad": float(np.linalg.norm(x)),
                "users": np.unique(fold.idx[:, 0]).tolist(),
            }
    return models, log


def audit(p):
    z = p.values - p.p
    ag = Policy(p)
    j = ag.walk(z, K)[0]
    out = {}
    for variant in ("naive", "delete", "replace", "branch", "rest"):
        r = ag.target(z, variant)[0]
        rows = []
        for i in range(K):
            key = p.rows, j[:, i]
            zz = z.copy()
            zz[key] += 1 - 2 * p.values[key]
            rr = ag.target(zz, variant)[0]
            e = np.abs(r[key] - rr[key])
            rows.append([int((e > 1e-10).sum()), float(e.mean()), float(e.max())])
        out[variant] = rows
    t = ag.target(z, "branch")[0]
    brute = np.stack([ag.walk(z, K, np.full(p.n, i))[1] for i in range(32)], axis=1)
    assert np.allclose(t, brute)
    out["brute"] = float(np.abs(t - brute).max())
    return out


def pilot(root, o, small):
    p = Panel(root, "fit", 2500 if small else None)
    d = Panel(root, "dev", 2000 if small else None)
    a = audit(Panel(root, "fit", 512))
    save(o / "audit.json", a)
    results = {}
    raw = {}
    for scale in [0.055] if small else [0.055, 0.018]:
        weights, logs = train(p, scale=scale)
        save(o / f"log{scale}.json", logs)
        for variant, history in weights.items():
            key = f"{variant}{scale}"
            raw[key] = np.array(history)
            row = []
            for i, w in enumerate(history):
                j = Policy(d, w, scale).walk(d.values - d.p, K)[0]
                raw[key + str(i)] = j.astype(np.int8)
                row.append(metric(d, scores(d, j)[:, -1]))
            results[key] = row
            print(key, [round(t[0], 5) for t in row], flush=True)
    save(o / "results.json", results)
    np.savez_compressed(o / "queries.npz", **raw)
    save(
        o / "done.json",
        {"input": str(root), "code": digest(Path(__file__)), "small": small},
    )


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            pilot(Path(sys.argv[1]), out, "smoke" in sys.argv)
        except Exception:
            traceback.print_exc(file=f)
            raise
