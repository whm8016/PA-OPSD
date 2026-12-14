"""Evolution of question credits by masked feedback from peer records."""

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


def order(p, w):
    return np.argsort(-w, axis=1, kind="stable")


class Cache:
    def __init__(self, p):
        self.p = p
        self.z = p.values - p.p
        ix = p.idx[:, 0, None] * 100000 + p.q
        assert p.q.max() < 100000
        _, inv, n = np.unique(ix, return_inverse=True, return_counts=True)
        self.a = (1 / n[inv.ravel()]).reshape(ix.shape)
        self.n = self.sum(np.ones_like(p.p))
        self.v = self.sum(self.z**2)

    def sum(self, v):
        return np.bincount(self.p.q.ravel(), (v * self.a).ravel(), minlength=20000)

    def fit(self, r, prior=40):
        return self.sum(self.z * r) / np.sqrt(
            (self.v + prior * 0.20) * (self.n + prior)
        )


def teacher(z, j, k, honest=True):
    take = np.take_along_axis(z, j[:, : k + 1], 1)
    s = take[:, :k].sum(1, keepdims=True)
    if not honest:
        return s / k
    t = np.broadcast_to(s, z.shape).copy()
    # Candidate's own outcome never grades its predictive value.
    np.put_along_axis(t, j[:, :k], s - take[:, :k] + take[:, k, None], 1)
    return t / k


def evolve(cache, init, k=8, prior=40, honest=True, rounds=3, mix=0.5):
    p = cache.p
    w = init
    history = []
    for i in range(rounds):
        target = teacher(cache.z, order(p, w), k, honest)
        c = cache.fit(target, prior)
        if i:
            c = (1 - mix) * c + mix * history[-1]
        history.append(c)
        w = c[p.q] + 0.01 * p.ent
    return history


def dev(root, o):
    p = Panel(root, "fit")
    d = Panel(root, "dev")
    cache = Cache(p)
    result = {}
    raw = {}

    def evalq(key, w):
        j = order(d, w)[:, :4]
        raw[key] = j.astype(np.int8)
        result[key] = metric(d, scores(d, j)[:, -1])
        return round(result[key][0], 5)

    for prior in [15, 60]:
        for k in [4, 12, 31]:
            for honest in [True, False] if k == 4 else [True]:
                hist = evolve(cache, p.ent, k=k, prior=prior, honest=honest)
                name = f"{prior}_{k}_{honest}"
                print(
                    name,
                    [
                        evalq(f"{name}_{i}", w[d.q] + 0.01 * d.ent)
                        for i, w in enumerate(hist)
                    ],
                    flush=True,
                )
                raw[name] = np.array(hist)
    for recency in [0, 0.01, 0.02]:
        for b in [0, 0.01, 0.03]:
            w = raw["60_12_True"][-1]
            m = w[d.q] + b * d.ent + recency * d.rank
            print(recency, b, evalq(f"t{recency}_{b}", m))
    save(o / "results.json", result)
    np.savez_compressed(o / "records.npz", **raw)
    save(o / "done.json", {"code": digest(Path(__file__)), "input": str(root)})


if __name__ == "__main__":
    o = Path(sys.argv[2])
    o.mkdir(parents=True, exist_ok=False)
    with (o / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            dev(Path(sys.argv[1]), o)
        except Exception:
            traceback.print_exc(file=f)
            raise
