"""Combine checked scores by same student and reply. Carry correlated missingness through contrasts."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .cross_queue import load, read, sha

KEYS = [
    "history_score",
    "strategy_score",
    "coherence_score",
    "comprehension_score",
    "mean",
    "overall_score",
]


def vector(score):
    if score is None:
        return None
    v = [score[k] for k in KEYS[:4]]
    x = np.array(v + [sum(v) / 4, score[KEYS[-1]]], float)
    assert (x >= 1).all() and (x <= 5).all()
    return x


def bounds(x, coef):
    # The same absent score cancels when a reply is shared between arms.
    weights = Counter()
    for arm, w in coef.items():
        weights[x["source"][arm]] += w
    lo, hi = np.zeros(6), np.zeros(6)
    for key, w in weights.items():
        v = vector(x["scores"][key])
        if v is None:
            lo += min(w, 5 * w)
            hi += max(w, 5 * w)
        else:
            lo += w * v
            hi += w * v
    return lo, hi


def exact(values):
    d = Counter({0: 1})
    for v in values:
        if not v:
            continue
        dist = Counter()
        for k, num in d.items():
            dist[k + int(v)] += num
            dist[k - int(v)] += num
        d = dist
    return sum(n for k, n in d.items() if abs(k) >= abs(int(sum(values)))) / sum(
        d.values()
    )


def stat(rows, coef):
    if not rows:
        return None
    q, j = np.unique([x["qid"] for x in rows], return_inverse=True)
    z = np.array([bounds(x, coef) for x in rows])
    n = len(q)
    weights = np.random.default_rng(42).multinomial(n, [1 / n] * n, size=10000)
    sums = np.zeros((n, 2, len(KEYS)))
    np.add.at(sums, j, z)
    group_n = np.bincount(j)
    dist = (weights @ sums.reshape(n, -1)) / (weights @ group_n)[:, None]
    dist = dist.reshape(-1, 2, len(KEYS))
    result = {
        "n": len(rows),
        "clusters": n,
        "bounds": z.mean(axis=0).tolist(),
        "ci": [
            np.quantile(dist[:, s, :], p, axis=0).tolist()
            for s, p in enumerate([0.025, 0.975])
        ],
        "equal_q": (sums / group_n[:, None, None]).mean(axis=0).tolist(),
    }
    if np.array_equal(z[:, 0], z[:, 1]) and len(coef) >= 2:
        y = sums[:, 0, 4] * 4
        assert np.array_equal(y, y.round())
        result.update(
            flip_p=exact(y.astype(int)),
            wtl=[int((np.sign(z[:, 0, 4]) == k).sum()) for k in (1, 0, -1)],
        )
    return result


def report(rows):
    result = {"keys": KEYS, "arms": {}, "pairs": {}}
    for a in "ABCD":
        result["arms"][a] = dict(
            **stat(rows, {a: 1}), valid=sum(x["scores"][a] is not None for x in rows)
        )
    for name, c in {
        "BA": {"A": -1, "B": 1},
        "DA": {"A": -1, "D": 1},
        "CA": {"C": 1, "A": -1},
        "DB": {"D": 1, "B": -1},
        "DC": {"D": 1, "C": -1},
        "interaction": {"A": 1, "B": -1, "C": -1, "D": 1},
    }.items():
        complete = [x for x in rows if all(x["scores"][k] is not None for k in c)]
        result["pairs"][name] = {
            "full": stat(rows, c),
            "complete": stat(complete, c),
            "observed_means": {
                k: np.mean([vector(x["scores"][k]) for x in complete], axis=0).tolist()
                for k in c
            }
            if complete
            else {},
        }
    for name, p in {
        "strict": lambda r: r["strict"],
        "cited": lambda r: r["cited"],
        "gained": lambda r: r["matched_B"] and not r["matched_A"],
        "lost": lambda r: not r["matched_B"] and r["matched_A"],
        "same": lambda r: r["matched_A"] == r["matched_B"],
        "changed_diagnosis": lambda r: r["switched"],
        "same_diagnosis": lambda r: not r["switched"],
    }.items():
        subset = [x for x in rows if p(x)]
        result.setdefault("subgroups", {})[name] = stat(subset, {"A": -1, "B": 1})
    return result


def run(root, dest):
    assert __debug__
    ev = root / "evaluation"
    q = root / "queue01"
    cfg = load(ev / "config.json")
    assert cfg == load(root / "checked.json") and cfg["queue"] == sha(
        q / "manifest.json"
    )
    queue = load(q / "manifest.json")
    assert queue["jobs_hash"] == sha(q / "jobs.jsonl") and queue["links_hash"] == sha(
        q / "links.jsonl"
    )
    assert queue["paired_hash"] == sha(root / "main01/paired.jsonl")
    ids = cfg["protocol"]["ids"]
    jobs = read(q / "jobs.jsonl")
    attempts = [load(f) for f in (ev / "attempts").glob("*.json")]
    calls = read(ev / "calls.jsonl")
    scores = read(ev / "scores.jsonl")
    failures = read(ev / "failures.jsonl") if (ev / "failures.jsonl").exists() else []
    assert (
        len(jobs) == len(attempts) == len(calls) == len(scores) + len(failures) <= 141
    )
    for rows in [attempts, calls, scores + failures]:
        assert sorted(x["slot"] for x in rows) == list(range(1, len(jobs) + 1))
        for x in rows:
            job = jobs[x["slot"] - 1]
            assert x["id"] == job["id"] and x["arm"] == job["arm"]
    assert all(x["model"] == cfg["protocol"]["judge"] for x in calls if "model" in x)
    assert {x["slot"] for x in scores} <= {
        x["slot"] for x in calls if x.get("status") == 200
    }
    cache = {(x["id"], x["arm"]): x["content_scores"] for x in scores}
    source = (
        root.parent / "grounded_opd_bupt_20261215_r1/uniform/evaluation/scores.jsonl"
    )
    assert sha(source) == queue["score_hash"]
    old = {v["id"]: v["content_scores"] for v in read(source) if v["arm"] == "uniform"}
    merged = []
    for v, r, i in zip(
        read(root / "main01/paired.jsonl"), read(q / "links.jsonl"), ids, strict=True
    ):
        assert v["id"] == i == r["id"] and r["previous"] == old.get(i)
        cache[i, "A"] = old.get(i)
        merged.append(
            {
                "id": i,
                "qid": v["qid"],
                "i": v["i"],
                "source": r["source"],
                "strict": v["strict"],
                "switched": v["old"] != v["released"],
                "cited": bool(v["refs"]),
                "matched_A": v["A"]["matched"],
                "matched_B": v["B"]["matched"],
                "scores": {a: cache.get((i, r["source"][a])) for a in "ABCD"},
            }
        )
    out = report(merged)
    out["accounting"] = {
        "calls": len(calls),
        "valid": len(scores),
        "failures": len(failures),
        "retries": 0,
        "model": cfg["protocol"]["judge"],
        "endpoint": cfg["protocol"]["endpoint"],
        "usage": {
            k: sum((v.get("usage") or {}).get(k, 0) for v in calls)
            for k in ["prompt_tokens", "completion_tokens", "total_tokens"]
        },
        "usage_known": sum(bool(v.get("usage")) for v in calls),
    }
    dest.mkdir()
    with (dest / "paired.jsonl").open("x", encoding="utf8") as f:
        for r in merged:
            print(json.dumps(r, ensure_ascii=False), file=f)
    (dest / "summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False), "utf8"
    )
    print(out["accounting"])
    for k, v in out["arms"].items():
        print(k, v["valid"], [a[4] for a in v["bounds"]])
    for k, v in out["pairs"].items():
        print(k, [[a[4] for a in v["full"][f]] for f in ["bounds", "ci"]])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
