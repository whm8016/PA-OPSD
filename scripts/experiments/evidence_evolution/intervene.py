"""Exact conditional randomization of the first answer on otherwise real traces."""

import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from scripts.experiments.evidence_evolution.confirm import load
from scripts.experiments.evidence_evolution.learn import digest, save


def path(p, w, kind, first=None, forced=None, ban=None):
    s = np.zeros(len(p.p))
    prev = np.full(p.n, 0.5)
    used = np.zeros_like(p.p, dtype=bool)
    if ban is not None:
        used[p.rows, ban] = True
    offset = w[p.q] if kind == "trained" else np.zeros_like(p.p)
    js = []
    for t in range(5):
        if kind == "fixed":
            score = p.rank
        elif kind == "topic":
            score = p.rank * 0.49 + p.match * np.where(prev[:, None] == 1, 0.0, 1.0)
        elif kind == "difficulty":
            score = -abs(p.p - (0.5 - 0.3 * (prev[:, None] - 0.5)))
        else:
            odds = p.p / (1 - p.p) * np.exp(s[:, None] / (0.6 + 0.18 * t))
            score = 0.055 * 4 * odds / (1 + odds) ** 2 + offset
        j = np.where(used, -np.inf, score).argmax(1)
        key = p.rows, j
        used[key] = True
        prev = p.values[key] if t or forced is None else np.full(p.n, forced)
        if t == 0 and forced is not None:
            assert np.array_equal(j, first)
        s += prev - p.p[key]
        js.append(j)
    return np.stack(js, 1)


def summarize(p, x):
    # Student and target cluster score, conservative no intersection subtraction
    s = x.mean()
    delta = x - s

    def sq(k):
        v = np.bincount(k, weights=delta)
        return v @ v

    e = np.sqrt(sq(p.idx[:, 0]) + sq(p.task)) / p.n
    return [
        float(s),
        float(s - 1.96 * e),
        float(s + 1.96 * e),
        float(abs(x).mean()),
        float((abs(x) > 1e-10).mean()),
    ]


def execute(src, o):
    root = Path(json.loads((src / "done.json").read_text())["source"])
    p = load(root, "test")
    w = np.load(src / "credits42.npz")["branch"][-1]
    actual = np.load(src / "actions42.npz")["branch3"]
    results = {}
    raw = {}
    for name in ("fixed", "trained", "fisher", "difficulty", "topic"):
        j = path(p, w, name)
        if name == "trained":
            assert np.array_equal(j[:, :4], actual)
        first = j[:, 0]
        prob = p.p[p.rows, first]
        records = {}
        for b in (0, 1):
            lookup = path(p, w, name, first, b)
            masked = path(p, w, name, ban=first)
            raw[name + str(b)] = lookup
            raw[name + "blocked"] = masked
            for variant, k in [
                ("delete", lookup[:, 1:4]),
                ("replace", lookup[:, 1:5]),
                ("branch", masked[:, :4]),
            ]:
                assert (k != first[:, None]).all()
                y = p.values[p.rows[:, None], k]
                for typ, z in (("raw", y), ("center", y - p.p[p.rows[:, None], k])):
                    records.setdefault(variant + "_" + typ, []).append(z.mean(1))
        for k, (a, b) in records.items():
            conditional = prob * (1 - prob) * (b - a)
            raw[name + "_" + k] = conditional
            results[name + "_" + k] = summarize(p, conditional)
            if k.startswith("branch") or name == "fixed":
                assert np.max(abs(conditional)) == 0
        print(name, results[name + "_delete_center"], flush=True)
    save(o / "summary.json", results)
    np.savez_compressed(o / "paths.npz", **raw)
    save(o / "done.json", {"src": str(src), "code": digest(Path(__file__)), "n": p.n})


if __name__ == "__main__":
    src, o = map(Path, sys.argv[1:3])
    o.mkdir(parents=True, exist_ok=False)
    with (o / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            execute(src, o)
        except Exception:
            traceback.print_exc(file=f)
            raise
