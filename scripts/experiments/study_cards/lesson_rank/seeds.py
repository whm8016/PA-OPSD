"""Post-hoc seed-paired analysis. Keep every within-student outcome together by question."""

import json
import sys
from pathlib import Path

import numpy as np

from ..harness.cross_scores import exact
from .pack import OLD, PARENT, REP, WARM, load, read, sha, write

PAIRS = [
    (42, WARM / "sft420", OLD / "uniform"),
    (314, REP / "sft314", REP / "joint314"),
    (2718, REP / "sft2718", REP / "joint2718"),
]


def flags(row):
    used = set(row["used"])
    return {
        "cited": bool(used),
        "backed": row["backed"],
        "off": bool(used - set(row["visible"])),
        "wrong": bool(used & (set(row["visible"]) - set(row["good"]))),
        "missing": bool(row["not_prior"]),
        "absent": bool(row["absent"]),
        "adjacent": row["adjacent"],
        "nonadj_backed": row["backed"] and not row["backed_adj"],
    }


def summarize(rows, key):
    q, j = np.unique([x["qid"] for x in rows], return_inverse=True)
    a, b = [np.array([int(x[k][key]) for x in rows]) for k in ("sft", "joint")]
    group = np.bincount(j, weights=b - a).astype(int)
    w = np.random.default_rng(42).multinomial(len(q), [1 / len(q)] * len(q), size=10000)
    boot = (w @ group) / (w @ np.bincount(j))
    return {
        "n": len(rows),
        "clusters": len(q),
        "sft": int(a.sum()),
        "joint": int(b.sum()),
        "gain": int(sum(a < b)),
        "loss": int(sum(a > b)),
        "diff": float(np.mean(b - a)),
        "ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "p": exact(group),
    }


def run(src, out):
    assert __debug__
    out.mkdir()
    obj = load(src / "summary.json")
    raw = read(src / "audit.jsonl")
    rows = []
    runs = {}
    for seed, left, right in PAIRS:
        p, q = [load(d / "config.json") for d in (left, right)]
        assert all(
            p[k] == q[k]
            for k in [
                "base",
                "parent",
                "ids",
                "dev",
                "batch",
                "lr",
                "seed",
                "init_seed",
                "pin",
                "warm_entry",
            ]
        )
        assert (
            p["parent"] == PARENT
            and q["seed"] == seed
            and q["ce"] == 0.5
            and p.get("ce", 1) == 1
        )
        assert len(p["ids"]) == 420 and len(p["dev"]) == 140
        for d in [left, right]:
            v = load(d / "verified.json")
            assert v["updates"] == 105 and v["sha256"] == obj["files"][d.name]["hash"]
            runs[d.name] = {"config": sha(d / "config.json"), "adapter": v["adapter"]}
        arms = [[v for v in raw if v["arm"] == d.name] for d in [left, right]]
        for a, b, i in zip(*arms, p["dev"], strict=True):
            assert (
                a["id"] == b["id"] == i
                and a["good"] == b["good"]
                and a["qid"] == b["qid"]
            )
            rows.append(
                {
                    "id": i,
                    "seed": seed,
                    "qid": a["qid"],
                    "eligible": bool(a["good"]),
                    "sft": flags(a),
                    "joint": flags(b),
                }
            )
    write(out / "pairs.jsonl", rows)
    groups = {str(s): [v for v in rows if v["seed"] == s] for s, _, _ in PAIRS}
    repeated = []
    for triple in zip(*groups.values(), strict=True):
        assert len({r["id"] for r in triple}) == len({r["qid"] for r in triple}) == 1
        repeated.append(
            {
                "qid": triple[0]["qid"],
                **{
                    m: {"backed": all(r[m]["backed"] for r in triple)}
                    for m in ["sft", "joint"]
                },
            }
        )
    assert len({x["id"] for x in rows}) == 140
    groups.update(
        all=rows,
        eligible=[x for x in rows if x["eligible"]],
        both_cite=[x for x in rows if x["sft"]["cited"] and x["joint"]["cited"]],
    )
    result = {
        k: {key: summarize(g, key) for key in g[0]["sft"]} for k, g in groups.items()
    }
    result["stable"] = summarize(repeated, "backed")
    result["runs"] = runs
    (out / "summary.json").write_text(json.dumps(result, indent=2), "utf8")
    print(result["stable"])
    for k, v in result["all"].items():
        print(k, v)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
