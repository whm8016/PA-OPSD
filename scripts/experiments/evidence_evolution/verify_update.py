"""Recompute the training direction and closed-form solution from independent aggregations."""

import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from scripts.experiments.evidence_evolution.branch import Policy
from scripts.experiments.evidence_evolution.confirm import load
from scripts.experiments.evidence_evolution.learn import digest, save


def check(src):
    log = json.loads((src / "train42.json").read_text())
    p = load(Path(json.loads((src / "done.json").read_text())["source"]), "fit")
    weights = np.load(src / "credits42.npz")["branch"]
    x = np.zeros(20000)
    v = np.zeros_like(x)
    n = np.zeros_like(x)
    previous = np.zeros_like(x)
    receipts = []
    seen = set()
    from copy import copy

    for t in range(3):
        users = log[f"branch{t}"]["users"]
        assert seen.isdisjoint(users)
        seen.update(users)
        i = np.isin(p.idx[:, 0], users)
        a = copy(p)
        a.rows = np.arange(i.sum())
        a.p = p.p[i]
        a.q = p.q[i]
        z = p.values[i] - a.p
        r = Policy(a, previous).target(z, "branch")[0]
        for u in np.split(np.arange(len(z)), 1 + np.flatnonzero(np.diff(p.idx[i, 0]))):
            q = a.q[u].ravel()
            ids, rev, counts = np.unique(q, return_inverse=True, return_counts=True)
            n[ids] += 1
            x[ids] += np.bincount(rev.ravel(), (z[u] * r[u]).ravel()) / counts
            v[ids] += np.bincount(rev.ravel(), (z[u] ** 2).ravel()) / counts
        diag = np.sqrt((n + 40) * (v + 8))
        grad = diag * previous - x
        residual = weights[t] * diag - x
        err = np.max(abs(residual))
        assert err < 1e-9

        def loss(w, diag=diag):
            return (0.5 * diag * w - x) @ w

        eps = 1e-6
        j = int(np.argmax(abs(grad)))
        delta = np.zeros_like(x)
        delta[j] = eps
        fd = (loss(previous + delta) - loss(previous - delta)) / (2 * eps)
        assert np.isclose(fd, grad[j], atol=1e-6) and loss(weights[t]) < loss(previous)
        receipts.append(
            {
                "prior_gradient_l2": float(np.linalg.norm(grad)),
                "weight_delta": float(np.linalg.norm(weights[t] - previous)),
                "residual_max": float(err),
                "objective_decrease": float(loss(previous) - loss(weights[t])),
                "finite_difference": float(fd),
                "analytic": float(grad[j]),
                "item": j,
            }
        )
        previous = weights[t]
    assert seen == set(p.idx[:, 0])
    return receipts


if __name__ == "__main__":
    base, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            for source in ("confirm_x01", "confirm_e01", "time_fit01"):
                save(out / (source + ".json"), check(base / source))
            save(out / "done.json", {"code": digest(Path(__file__))})
        except Exception:
            traceback.print_exc(file=f)
            raise
