"""Student paired effects with repeated students for the same current question kept together."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .prepare import load, read, sha, write


def metric(r, digits):
    # The first n-1 positions are teacher forced through a common prefix.
    # At the final position every digit is scored in both contexts.
    vals = np.array(r["digit_logp"])
    end = vals[:, -1, :]
    prefix = np.array([int(s) for s in r["high"]])
    a, b = r["a"], r["b"]
    both = np.array([a, b])
    greedy = np.array(r["greedy"])
    hit = (greedy[:, :-1] == np.array(digits)[prefix]).all(axis=-1)
    log_pref = vals[:, np.arange(len(prefix)), prefix].sum(-1)
    out = {
        "prefix_mass": float(np.exp(log_pref).mean()),
        "free_prefix": float(hit.mean()),
    }
    for name, z in [
        ("prev2", -2),
        ("prev", -1),
        ("copy", 0),
        ("next", 1),
        ("next2", 2),
    ]:
        yes = end[np.arange(2), both + z]
        no = end[np.arange(2), both[::-1] + z]
        out[name] = float(np.mean(yes - no))
        out[name + "_mass"] = float(np.mean(np.exp(log_pref + yes)))
        out[name + "_null"] = float(np.mean(np.exp(log_pref + no)))
        out[name + "_conditional"] = float(np.mean(np.exp(yes)))
        predicted = greedy[:, -1] == np.array(digits)[both + z]
        out[name + "_argmax"] = float(predicted.mean())
        out[name + "_free"] = float((hit & predicted).mean())
    out["contrast"] = out["prev"] - out["prev2"]
    out["successor"] = out["next"] - out["next2"]
    out["near_minus_far"] = (out["contrast"] + out["successor"]) / 2
    out["direction"] = out["prev"] - out["next"]
    out["mass_change"] = out["prev_mass"] - out["prev_null"]
    return out


def summarize(rows, arms):
    n = len(rows)
    questions, j = np.unique([v["qid"] for v in rows], return_inverse=True)
    m = len(questions)
    rng = np.random.default_rng(42)
    w = rng.multinomial(m, [1 / m] * m, size=10000)
    keys = list(rows[0][arms[0]])
    result = {"n": n, "clusters": m}
    den = np.bincount(j)
    totals = (w @ den)[:, None]
    mats = {a: np.array([[v[a][k] for k in keys] for v in rows]) for a in arms}
    for i, a in enumerate(arms):
        for b in arms[:i]:
            mats[a + "-" + b] = mats[a] - mats[b]
    for a, x in mats.items():
        sums = np.zeros((m, len(keys)))
        np.add.at(sums, j, x)
        boot = (w @ sums) / totals
        ci = np.quantile(boot, [0.025, 0.975], axis=0)
        equal = sums / den[:, None]
        result[a] = {}
        for l, k in enumerate(keys):
            stats = {
                "mean": float(x[:, l].mean()),
                "ci": ci[:, l].tolist(),
                "median": float(np.median(x[:, l])),
                "sum": float(x[:, l].sum()),
                "equal_questions": float(equal[:, l].mean()),
            }
            if k in [
                "contrast",
                "prev",
                "copy",
                "successor",
                "near_minus_far",
                "direction",
            ]:
                counts = [int(sum(np.sign(equal[:, l]) == g)) for g in [1, 0, -1]]
                pos, _, neg = counts
                stats.update(
                    signs=counts,
                    sign_p=float(binomtest(pos, pos + neg).pvalue)
                    if pos + neg
                    else 1.0,
                )
            result[a][k] = stats
    return result


def run(root, mode, out):
    assert __debug__
    part = root / mode
    cfg = load(part / "verified.json")
    panel = read(root / "packet/inputs.jsonl")[: cfg["rows"]]
    arms = list(cfg["files"])
    assert arms == ["sft420", "uniform", "paired"]
    merged = [{k: v for k, v in r.items() if k != "ids"} for r in panel]
    for a in arms:
        f = part / (a + ".jsonl")
        assert sha(f) == cfg["files"][a]["hash"]
        for r, x in zip(merged, read(f), strict=True):
            assert r["id"] == x["id"]
            r[a] = metric(x, cfg["binding"]["config"]["digits"])
    results = {}
    for name, rows in {
        "all": merged,
        **{
            key: [x for x in merged if x[key]]
            for key in ["no_image", "mixed", "has_good"]
        },
    }.items():
        if not rows:
            continue
        results[name] = summarize(rows, arms)
    out.mkdir()
    write(out / "paired.jsonl", merged)
    counts = Counter(str(x["a"]) + "-" + str(x["b"]) for x in merged)
    results["patterns"] = dict(counts)
    (out / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False), "utf8"
    )
    for a in arms:
        print(
            mode,
            a,
            {
                k: round(results["all"][a][k]["mean"], 6)
                for k in [
                    "prev",
                    "prev2",
                    "contrast",
                    "copy",
                    "successor",
                    "prefix_mass",
                    "prev_free",
                    "prev_mass",
                ]
            },
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
