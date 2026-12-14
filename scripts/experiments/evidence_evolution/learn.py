"""Outcome-blind selectors, full information counterfactual losses on fit users only."""

import argparse
import json
import traceback
from pathlib import Path

import numpy as np
from scipy.special import logit

from scripts.experiments.evidence_evolution.prepare import digest, save

K = 4


class Panel:
    def __init__(self, root, split, limit=None, strict=False):
        self.root = root
        self.split = split
        with np.load(root / (split + ".npz")) as f:
            self.idx = f["idx"][:limit]
            a = f["history"][:limit]
            self.match = f["related"][:limit].astype(float)
        assert (a[:, :, 3] < self.idx[:, None, 1]).all()
        self.n = len(a)
        self.rows = np.arange(len(a))
        self.values = a[:, :, 2].copy()
        self.q = a[:, :, 1]
        self.t = a[:, :, 0]
        self.age = self.idx[:, 1, None] - self.t
        self.rank = np.broadcast_to(np.arange(32)[None, :] / 31.0, self.q.shape)
        table = np.zeros((max(20000, int(self.q.max()) + 1), 2))
        for k, v in json.loads((root / "reference.json").read_text())["counts"].items():
            table[int(k)] = v
        m, s = table[self.q].transpose(2, 0, 1)
        if strict:
            with np.load(root / (split + "_prior.npz")) as f:
                m, s = f["m"][:limit], f["s"][:limit]
        self.p = (s + 4) / (m + 6)
        self.count = m
        self.mass = np.log1p(m) / 6
        self.ent = self.p * (1 - self.p) * 4
        self.recency = 1 - np.log1p(self.age) / 18
        self.task = np.unique(self.idx[:, 2], return_inverse=True)[1].reshape(-1)
        self.den = np.bincount(self.task)[self.task]
        self.label = self.idx[:, 3]

    def view(self):
        return State(self)


class State:
    def __init__(self, p):
        self.p = p
        self.blocked = np.zeros_like(p.q, dtype=bool)
        self.choices = []
        self.s = np.zeros(p.n)
        self.ok = np.zeros(p.n)
        self.spread = np.ones_like(p.p)

    def observe(self, j):
        p = self.p
        key = (p.rows, j)
        assert not self.blocked[key].any()
        self.choices.append(j.copy())
        self.blocked[key] = True
        y = p.values[key]
        self.ok += y
        self.s += y - p.p[key]
        self.spread = np.minimum(
            self.spread, np.log1p(abs(p.t - p.t[key][:, None])) / 18
        )

    def features(self, adaptive=True):
        p = self.p
        feats = [
            p.rank,
            p.rank**6,
            p.match,
            p.recency,
            p.mass,
            p.ent,
            p.p,
            p.p**2,
            p.ent * p.mass,
            p.match * p.ent,
        ]
        if self.choices:
            feats.extend([self.spread, self.spread * p.ent])
            if adaptive:
                ability = self.s[:, None] / (1 + len(self.choices) * 0.25)
                feats.extend(
                    [
                        x * ability
                        for x in (p.rank, p.match, p.mass, p.ent, p.p, self.spread)
                    ]
                )
        return feats

    def choose(self, score):
        return np.where(self.blocked, -np.inf, score).argmax(1)

    def query(self, w, adaptive=True):
        f = self.features(adaptive)
        score = sum(a * b for a, b in zip(f, w, strict=True))
        self.observe(self.choose(score))


def solve(state, method, mask):
    p = state.p
    step = len(state.choices)
    y = p.label.astype(float)
    use = np.where(mask)[0]
    if method != "naive":
        count = np.bincount(p.task[use], minlength=int(p.task.max() + 1))
        total = np.bincount(p.task[use], weights=y[use], minlength=len(count))
        y = (y * count[p.task] - total[p.task]) / np.maximum(1, count[p.task] - 1)
        use = use[count[p.task[use]] >= 2]
    else:
        y -= y[mask].mean()
    z = p.values - p.p
    # Terminal credit holds the final four-slot denominator fixed.
    reward = 2 * (y - state.s / 6)[:, None] * z - z * z / 6
    live = (~state.blocked[use]).astype(float)

    def center(x):
        x = x[use] * live
        return (x - x.sum(1, keepdims=True) / (32 - step) * live).reshape(-1)

    x = np.stack([center(v) for v in state.features(method != "blind")], axis=1)
    r = center(reward)
    grad0 = -x.T @ r / len(x)
    gram = x.T @ x / len(x) + np.eye(x.shape[1]) * 0.002
    w = np.linalg.solve(gram, -grad0)
    assert np.isfinite(w).all()
    return w, {
        "users": len(set(p.idx[use, 0])),
        "rows": len(use),
        "initial_grad": float(np.linalg.norm(grad0)),
        "change": float(np.linalg.norm(w)),
        "stationarity": float(np.linalg.norm(gram @ w + grad0)),
        "gain": float(-grad0 @ w / 2),
    }


def train(p, method, seed):
    state = p.view()
    rng = np.random.default_rng(seed)
    u, inv = np.unique(p.idx[:, 0], return_inverse=True)
    partition = (rng.permutation(len(u)) % 4)[inv.reshape(-1)]
    weights = []
    trace = []
    for step in range(K):
        mask = (partition == step) if method != "batch" else np.ones(p.n, dtype=bool)
        w, receipt = solve(state, method, mask)
        weights.append(w.tolist())
        trace.append(receipt)
        state.query(w, method != "blind")
    return weights, trace, np.array(state.choices).T


def run(p, method, seed, weights=None):
    state = p.view()
    rng = np.random.default_rng(seed)
    for i in range(K):
        if method == "recent":
            score = p.rank
        elif method == "random":
            score = rng.random(p.rank.shape)
        elif method == "match":
            score = p.match + p.rank * 0.5
        elif method == "entropy":
            score = p.ent
        elif method == "fisher":
            b = logit(np.clip(p.p, 0.01, 0.99)) + state.s[:, None] / (1 + 0.22 * i)
            score = -abs(b)
        elif method == "once":
            if i == 0:
                score = sum(
                    a * b for a, b in zip(state.features(), weights[0], strict=True)
                )
        else:
            state.query(weights[i], method != "blind")
            continue
        state.observe(state.choose(score))
    return np.array(state.choices).T


def scores(p, choices):
    ii = p.rows[:, None], choices
    return np.cumsum(p.values[ii] - p.p[ii], axis=1)


def metric(p, s):
    u = p.task
    y = p.label
    order = np.lexsort((s, u))
    label = y[order]
    n = np.bincount(u)
    correct = np.bincount(u, weights=y)
    pairs = (n - correct) * correct
    # lexsort followed by exact mid-ranks
    ss = s[order]
    gg = u[order]
    start = np.r_[0, 1 + np.where((ss[1:] != ss[:-1]) | (gg[1:] != gg[:-1]))[0], len(y)]
    ranks = np.repeat((start[1:] + start[:-1] + 1) * 0.5, np.diff(start)) - np.repeat(
        np.cumsum(n) - n, n
    )
    wins = np.bincount(gg, weights=label * ranks) - correct * (correct + 1) / 2
    return (
        float(wins.sum() / pairs.sum()),
        float((wins[pairs > 0] / pairs[pairs > 0]).mean()),
        int(pairs.sum()),
    )


def main(a):
    o = a.out
    p = Panel(a.data, "fit", 2500 if a.smoke else None, a.strict)
    d = Panel(a.data, "dev", 2000 if a.smoke else None, a.strict)
    results = {}
    raw = {}
    models = {}
    for seed in a.seeds:
        for method in (
            "evolve",
            "blind",
            "naive",
            "batch",
            "once",
            "fisher",
            "entropy",
            "recent",
            "match",
            "random",
        ):
            key = method + str(seed)
            if method in ("evolve", "blind", "naive", "batch"):
                weights, trace, choices = train(p, method, seed)
                models[key] = {"weights": weights, "trace": trace}
                raw["fit_" + key] = choices.astype(np.int8)
                assert np.array_equal(choices, run(p, method, seed, weights))
            elif method == "once":
                weights = models["evolve" + str(seed)]["weights"]
            else:
                weights = None
            c = run(d, method, seed, weights)
            raw["dev_" + key] = c.astype(np.int8)
            results[key] = [metric(d, s) for s in scores(d, c).T]
            print(key, [round(r[0], 5) for r in results[key]], flush=True)
        if a.smoke:
            break
    results["all"] = [metric(d, (d.values - d.p).sum(1))]
    save(o / "results.json", results)
    save(o / "models.json", models)
    np.savez_compressed(o / "queries.npz", **raw)
    save(
        o / "done.json",
        {
            "data": str(a.data),
            "manifest": digest(a.data / "manifest.json"),
            "code": digest(Path(__file__)),
            "seeds": a.seeds,
            "smoke": a.smoke,
            "strict": a.strict,
        },
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("data", type=Path)
    arg.add_argument("out", type=Path)
    arg.add_argument("--smoke", action="store_true")
    arg.add_argument("--strict", action="store_true")
    arg.add_argument("--seeds", type=int, nargs="+", default=[42, 314, 2718])
    a = arg.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    with (a.out / "log.txt").open("w", encoding="utf8") as f:
        from contextlib import redirect_stdout

        with redirect_stdout(f):
            try:
                main(a)
            except Exception:
                traceback.print_exc(file=f)
                raise
