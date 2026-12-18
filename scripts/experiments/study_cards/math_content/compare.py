"""Within-learner means with question-level resampling and missing-score bounds."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..harness.cross_scores import KEYS
from ..lesson_rank.pack import load, read, sha, write


def val(r):
    if r["score"] is not None:
        return np.array([r["score"]] * 2)
    return np.array([[1.0] * 6, [5.0] * 6])


def aggregate(x, q):
    x = np.asarray(x)
    if not len(x):
        return None
    names, j = np.unique(q, return_inverse=True)
    n = len(names)
    number = np.bincount(j)
    sums = np.zeros((n, 2, 6))
    np.add.at(sums, j, x)
    draws = np.random.default_rng(42).multinomial(n, [1 / n] * n, size=10000)
    boot = ((draws @ sums.reshape(n, -1)) / (draws @ number)[:, None]).reshape(-1, 2, 6)
    ci = [
        np.quantile(boot[:, i], p, axis=0).tolist()
        for i, p in enumerate((0.025, 0.975))
    ]
    leave = {}
    if n > 1:
        for k, v in enumerate(names):
            leave[v] = ((sums.sum(0) - sums[k]) / (len(x) - number[k]))[:, 4].tolist()
    low, high = x[:, :, 4].T
    return {
        "n": len(x),
        "clusters": n,
        "bounds": x.mean(0).tolist(),
        "ci": ci,
        "equal_q": (sums / number[:, None, None]).mean(0).tolist(),
        "leave": leave,
        "positive": int(sum(low > 1e-8)),
        "negative": int(sum(high < -1e-8)),
        "tied_or_unknown": int(sum((low <= 1e-8) & (high >= -1e-8))),
    }


def contrast(rows, axis="math", matched=False, unclear=None):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        ok = {"error": False, "no_explicit_error": True, "unclear": unclear}[r["flag"]]
        stratum, treatment = (r["backed"], ok) if axis == "math" else (ok, r["backed"])
        if treatment is None or (matched and stratum is None):
            continue
        groups[(r["id"], r["qid"])][stratum if matched else "all", treatment].append(r)
    paired = []
    for (person, q), z in groups.items():
        entries = []
        for s in [True, False] if matched else ["all"]:
            yes, no = z[s, True], z[s, False]
            if not yes or not no:
                continue
            a = np.mean([val(r) for r in yes], axis=0)
            b = np.mean([val(r) for r in no], axis=0)
            entries.append(
                {
                    "stratum": s,
                    "positive": [r["arm"] for r in yes],
                    "negative": [r["arm"] for r in no],
                    "delta": (a - b[::-1]).tolist(),
                }
            )
        if entries:
            paired.append(
                {
                    "id": person,
                    "qid": q,
                    "strata": entries,
                    "delta": np.mean([r["delta"] for r in entries], axis=0).tolist(),
                }
            )
    return aggregate([v["delta"] for v in paired], [v["qid"] for v in paired]), paired


def run(src, out):
    assert __debug__
    f = src / "responses.jsonl"
    assert sha(f) == load(src / "verified.json")["sha"]
    rows = read(f)
    out.mkdir()
    groups = {
        "all": rows,
        "old": [r for r in rows if not r["additional"]],
        "new": [r for r in rows if r["additional"]],
        "without3816": [r for r in rows if r["qid"] != "3816"],
        "below_cap": [r for r in rows if not r["cap"]],
        "available": [r for r in rows if r["score"] is not None],
    }
    result = {}
    for name, subset in groups.items():
        tab = result[name] = {}
        for key, axis, match, u in [
            ("math", "math", False, None),
            ("citation", "cite", False, None),
            ("math_same_backing", "math", True, None),
            ("cite_same_math", "cite", True, None),
            ("unclear_error", "math", False, False),
            ("unclear_ok", "math", False, True),
        ]:
            tab[key], paired = contrast(subset, axis, match, u)
            if name == "all":
                write(out / (key + ".jsonl"), paired)
    summary = {}
    for name in sorted({r["arm"] for r in rows}) + ["all"]:
        part = [r for r in rows if r["arm"] == name or name == "all"]
        err = [r for r in part if r["flag"] == "error"]
        summary[name] = {
            "flags": dict(Counter(r["flag"] for r in part)),
            "missing": sum(r["score"] is None for r in part),
            "backed": sum(r["backed"] for r in part),
            "backed_error": sum(r["backed"] for r in err),
            "high_error": sum(bool(r["score"] and r["score"][4] >= 4) for r in err),
            "cap": sum(r["cap"] for r in part),
            "mean": aggregate([val(r) for r in part], [r["qid"] for r in part])[
                "bounds"
            ],
        }
    obj = {
        "comparisons": result,
        "summary": summary,
        "keys": KEYS,
        "seed": 42,
        "resamples": 10000,
        "input": sha(f),
        "code": sha(Path(__file__)),
    }
    (out / "summary.json").write_text(
        json.dumps(obj, indent=2, allow_nan=False), "utf8"
    )
    for k, d in result["all"].items():
        if d:
            print(
                k,
                d["n"],
                d["clusters"],
                *[np.round(np.array(d[t])[:, 4], 4) for t in ["bounds", "ci"]],
            )
    print(summary["all"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
