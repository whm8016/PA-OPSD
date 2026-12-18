"""Independent paired reconstruction using per-row weights. Assess common support and model effects."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .compare import aggregate, load, read, sha, write


def contrast_weights(rows, math=True, matched=False):
    clean = np.array([r["flag"] == "no_explicit_error" for r in rows])
    flagged = np.array([r["flag"] == "error" for r in rows])
    backed = np.array([r["backed"] for r in rows])
    pos, neg = (clean, flagged) if math else (backed, ~backed)
    match = (backed, ~backed) if math else (clean, flagged)
    rates = []
    for mask in match if matched else (np.ones(len(rows), bool),):
        high = pos & mask
        low = neg & mask
        if high.any() and low.any():
            rates.append(high / high.sum() - low / low.sum())
    return np.mean(rates, axis=0) if rates else None


def bound(rows, w):
    z = np.array(
        [
            [1 if x > 0 else 5, 5 if x > 0 else 1]
            if not r["score"]
            else [r["score"][4]] * 2
            for r, x in zip(rows, w, strict=True)
        ]
    )
    return w @ z


def run(root, out):
    assert __debug__
    d = root / "stats01"
    src = root / "panel01/responses.jsonl"
    assert sha(src) == load(d / "summary.json")["input"]
    rows = read(src)
    out.mkdir()
    assert len({(r["id"], r["text"]) for r in rows}) == len(rows) == 288
    expected = {
        key: {r["id"]: np.array(r["delta"])[:, 4] for r in read(d / (key + ".jsonl"))}
        for key in ["math", "citation", "math_same_backing", "cite_same_math"]
    }
    common = []
    common_m = []
    check = Counter()
    for uid in sorted({r["id"] for r in rows}):
        student = [r for r in rows if r["id"] == uid]
        got = {}
        for name, per_id in expected.items():
            w = contrast_weights(student, name.startswith("math"), "same" in name)
            if w is None:
                assert uid not in per_id
                continue
            np.testing.assert_allclose(bound(student, w), per_id[uid], atol=1e-10)
            check[name] += 1
            got[name] = w
        for v, m, e in [
            (common, "math", "citation"),
            (common_m, "math_same_backing", "cite_same_math"),
        ]:
            if m in got and e in got:
                y = bound(student, got[m] - got[e])
                v.append(
                    {
                        "i": student[0]["i"],
                        "qid": student[0]["qid"],
                        "math": bound(student, got[m]).tolist(),
                        "citation": bound(student, got[e]).tolist(),
                        "delta": y.tolist(),
                    }
                )
    result = {"checked": dict(check), "script": sha(Path(__file__)), "input": sha(src)}
    for name, v in [("same_students", common), ("same_students_strata", common_m)]:
        write(out / (name + ".jsonl"), v)
        result[name] = {}
        for item in ["math", "citation", "delta"]:
            t = aggregate(
                [np.repeat(np.array(z[item])[:, None], 6, axis=1) for z in v],
                [z["qid"] for z in v],
            )
            result[name][item] = {
                "n": len(v),
                "questions": t["clusters"],
                "bound": [b[4] for b in t["bounds"]],
                "ci": [b[4] for b in t["ci"]],
            }
        print(name, result[name])
    # Diagnostic linear fixed effects with additive student and arm offsets, no predictive fitting.
    ok = [r for r in rows if r["score"] and r["flag"] != "unclear"]
    x = np.array(
        [
            [
                1,
                int(r["flag"] != "error"),
                int(r["backed"]),
                int(r["cap"]),
                *[int(r["arm"] == a) for a in sorted({u["arm"] for u in ok})[1:]],
                *[int(r["id"] == b) for b in sorted({u["id"] for u in ok})[1:]],
            ]
            for r in ok
        ],
        float,
    )
    y = np.array([r["score"][4] for r in ok])
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    assert rank == x.shape[1]
    result["diagnostic"] = {
        "n": len(ok),
        "rank": int(rank),
        "math": float(beta[1]),
        "backed": float(beta[2]),
        "cap": float(beta[3]),
    }
    print(result["diagnostic"])
    (out / "audit.json").write_text(json.dumps(result, indent=2), "utf8")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
