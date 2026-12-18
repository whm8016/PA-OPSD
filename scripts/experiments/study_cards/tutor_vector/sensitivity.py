"""Post-hoc stress tests. Preserve the original model and its frozen decisions."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..completion_policy.evaluate import interval
from ..harness.cross_scores import exact, stat, vector
from ..lesson_rank.pack import NAMES, load, read, sha, write
from .fit import ALPHA, LAMBDAS, load_data
from .predict import kernel, pick, solve, tensors, values


def grade_pool(rows):
    # Exact integer contrast for the four component grades and six candidates.
    v = []
    by_q = Counter()
    for r in rows:
        assert r["scores"][r["source"]["main"]]
        if not all(r["scores"][a] for a in NAMES):
            continue
        s = [round(vector(r["scores"][a])[4] * 4) for a in NAMES]
        diff = 6 * s[NAMES.index(r["source"]["main"])] - sum(s)
        by_q[r["qid"]] += diff
        v.append(diff)
    m = interval(
        [r for r in rows if all(r["scores"][a] for a in NAMES)],
        {"main": 1, **dict.fromkeys(NAMES, -1 / 6)},
    )
    assert abs(sum(v) / 24 / len(v) - m["bounds"][0][4]) < 1e-10
    m["p"] = exact(list(by_q.values()))
    return m


def run(d, out):
    assert __debug__
    out.mkdir()
    records, lookup = load_data(d / "encode01")
    rows = read(d / "eval01/paired.jsonl")
    assert [r["id"] for r in records[420:]] == [r["id"] for r in rows]
    ref = np.array([lookup[r["target"]] for r in records[:420]], float)
    x = tensors(records, lookup)
    drafts, mean = x[:2]
    a, b = np.arange(420), np.arange(420, 560)
    K = kernel(x, a, a)
    cross = kernel(x, a, b)
    cfg = load(d / "fit01/model.json")
    grid = {}
    for reg in LAMBDAS:
        dx = cross @ solve(K, ref - mean[a], reg)
        for alpha in ALPHA:
            k = f"{reg}_{alpha}"
            pred = pick(values(drafts[420:], mean[b] + alpha * dx))
            same = 0
            for z, i in zip(rows, pred, strict=True):
                z["source"][k] = NAMES[i]
                same += int(NAMES[i] == z["source"]["main"])
            grid[k] = {
                "same": same,
                "grade": stat(rows, {k: 1}),
                "delta": stat(rows, {k: 1, "uniform": -1}),
            }
    assert grid[cfg["best"]]["same"] == 140
    # Hold candidate set, predicted strategy, current question, and weights fixed.
    # Exchange old solved/failed text embeddings with another learner on the same item.
    buckets = defaultdict(list)
    for i in b:
        buckets[records[i]["qid"], x[-1][i]].append(i)
    W = np.load(d / "fit01/weights.npz")["main"]
    swaps = []
    for group in buckets.values():
        if len(group) < 2:
            continue
        for i in group:
            for j in group:
                if i == j:
                    continue
                other = list(x)
                for h in [3, 4]:
                    other[h] = x[h].copy()
                    other[h][i] = x[h][j]
                diff = kernel(other, a, np.array([i])) @ W
                best = (drafts[i] @ (mean[i] + cfg["alpha"] * diff[0])).argmax()
                r = rows[i - 420]
                swaps.append(
                    {
                        "id": r["id"],
                        "donor": records[j]["id"],
                        "qid": r["qid"],
                        "original": r["source"]["main"],
                        "changed": NAMES[best] != r["source"]["main"],
                        "alternate": NAMES[best],
                    }
                )
    write(out / "swaps.jsonl", swaps)
    co = {"main": 1}
    freq = Counter(r["source"]["main"] for r in rows)
    co.update({k: -v / len(rows) for k, v in freq.items()})
    # Examine dependence on duplicated questions without deleting any from primary.
    qids = sorted({r["qid"] for r in rows})
    sums = {q: [0, 0, 0] for q in qids}
    from ..harness.cross_scores import bounds

    for r in rows:
        lo, hi = bounds(r, {"main": 1, "uniform": -1})
        s = sums[r["qid"]]
        s[0] += lo[4]
        s[1] += hi[4]
        s[2] += 1
    total = np.array(list(sums.values())).sum(0)
    drop = {}
    for q in qids:
        l, h, n = total - sums[q]
        drop[q] = [l / n, h / n]
    stats = {
        "grid": grid,
        "complete_pool": grade_pool(rows),
        "mix": interval(rows, co),
        "frequencies": dict(freq),
        "drop_q": drop,
        "swaps": len(swaps),
        "changed": sum(s["changed"] for s in swaps),
        "subjects": len({s["id"] for s in swaps}),
        "questions": len({s["qid"] for s in swaps}),
        "switched": len({s["id"] for s in swaps if s["changed"]}),
        "code": sha(Path(__file__)),
        "frozen": sha(d / "freeze01/lock.json"),
        "judge": 0,
    }
    (out / "results.json").write_text(json.dumps(stats, indent=2), "utf8")
    print(
        stats["subjects"],
        stats["questions"],
        stats["swaps"],
        stats["changed"],
        stats["switched"],
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
