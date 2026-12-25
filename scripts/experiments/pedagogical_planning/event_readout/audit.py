"""Paired, mechanical checks after freezing the exploratory predictions."""

import json
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np

from .run import lines, read, sha, write
from .score import compare, digits, memory, metrics, norm


def paired_mem(rows, k, metric):
    groups = {}
    for r in rows:
        ref = r["ref"][k]

        def valid(method, reference=ref, row=r):
            ans = row["memory"][method][k]["answer"]
            if metric == "exact":
                return int(norm(ans) == norm(reference))
            return int(bool(digits(reference)) and digits(ans) == digits(reference))

        groups.setdefault(r["cluster"], []).append(
            valid("structured") - valid("released")
        )
    ix = np.random.default_rng(42).integers(len(groups), size=(5000, len(groups)))
    delta = np.array([sum(v) for v in groups.values()])
    count = np.array([len(v) for v in groups.values()])
    vals = [d for v in groups.values() for d in v]
    return {
        "win": vals.count(1),
        "loss": vals.count(-1),
        "delta": sum(vals) / len(rows),
        "ci95": np.quantile(
            delta[ix].sum(1) / count[ix].sum(1), [0.025, 0.975]
        ).tolist(),
    }


def audit(out, p):
    score = p / "score01"
    fit = p / "refine01"
    assert all((d / "status").read_text() == "complete" for d in [fit, score])
    assert (
        sha(fit / "predictions.jsonl")
        == json.loads((fit / "receipt.json").read_text())["digest"]
    )
    write(
        out / "config.json",
        {
            "inputs": {
                str(f): sha(f)
                for f in [fit / "predictions.jsonl", score / "paired.jsonl"]
            },
            "api": 0,
            "bootstrap": 5000,
            "seed": 42,
        },
    )
    rows = list(read(score / "paired.jsonl"))
    for a, b in zip(rows, read(fit / "predictions.jsonl"), strict=True):
        assert a["id"] == b["id"]
        a["memory"]["structured"] = b["memory"]
        a["diagnosis"].update(b["diagnosis"])
    results = {}
    for name in ("stage2", "dev"):
        block = [r for r in rows if r["split"] == name]
        byid = {r["id"]: r for r in block}
        assert len(byid) == 140
        result = {
            "metrics": {},
            "compare": {},
            "memory": memory(block, "structured"),
            "memory_compare": {},
            "personal": {},
            "subsets": {},
        }
        for k in range(3):
            for metric in ("exact", "numeric"):
                result["memory_compare"][str(k + 1) + "_" + metric] = paired_mem(
                    block, k, metric
                )
        for view in ("prefix", "strict"):
            for arm in ("plain", "relative"):
                key = view + "_" + arm
                result["metrics"][key] = metrics(block, key)
                for base in ["released", view, view + "_stats", view + "_joint"] + (
                    [view + "_plain"] if arm == "relative" else []
                ):
                    result["compare"][key + " vs " + base] = compare(block, key, base)
                sub = [r for r in block if view + "_donor" in r]
                for r in sub:
                    r["diagnosis"][key + "_other"] = byid[r[view + "_donor"]][
                        "diagnosis"
                    ][key]
                result["personal"][key] = {
                    "own": metrics(sub, key),
                    "other": metrics(sub, key + "_other"),
                    "diff": compare(sub, key, key + "_other"),
                }
        for tag, sub in [
            ("no_ties", [r for r in block if r["n"] == 199]),
            ("unseen", [r for r in block if not r["seen"]]),
        ]:
            result["subsets"][tag] = {
                k: metrics(sub, k)
                for k in [
                    "prefix_plain",
                    "prefix_relative",
                    "strict_plain",
                    "strict_relative",
                    "released",
                ]
            }
        results[name] = result
        print(
            name,
            result["memory"],
            [(k, v["correct"], v["macro"]) for k, v in result["metrics"].items()],
        )
    write(out / "metrics.json", results)
    lines(out / "paired.jsonl", rows)


if __name__ == "__main__":
    out, p = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out)
    try:
        audit(out, p)
        (out / "status").write_text("complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
