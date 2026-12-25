"""Offline, four-class diagnostic and mechanical Memory checks only."""

import json
import shutil
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import features as feat
from .learn import digits, norm
from .run import LABELS, lines, read, root, sha, source, truth, write


def fscore(cm):
    div = cm.sum(-1) + cm.sum(-2)
    return (2 * np.diagonal(cm, axis1=-2, axis2=-1) / div.clip(min=1)).mean(-1)


def confusion(rows, k):
    c = np.zeros((4, 4), int)
    for r in rows:
        c[LABELS.index(r["gold"]), LABELS.index(r["diagnosis"][k])] += 1
    return c


def metrics(rows, k):
    c = confusion(rows, k)
    return {
        "n": len(rows),
        "correct": int(c.trace()),
        "macro": float(fscore(c)),
        "cm": c.tolist(),
        "support": c.sum(1).tolist(),
        "recall": (c.diagonal() / c.sum(1).clip(min=1)).tolist(),
    }


def compare(rows, a, b):
    clusters = defaultdict(list)
    for r in rows:
        clusters[r["cluster"]].append(r)
    ix = np.random.default_rng(42).integers(len(clusters), size=(5000, len(clusters)))

    def sims(k):
        mat = np.stack([confusion(v, k) for v in clusters.values()])
        return fscore(mat[ix].sum(1))

    win = loss = 0
    for r in rows:
        x, y = [r["diagnosis"][k] == r["gold"] for k in [a, b]]
        win += x and not y
        loss += y and not x
    return {
        "win": win,
        "loss": loss,
        "n": len(rows),
        "clusters": len(clusters),
        "delta": metrics(rows, a)["macro"] - metrics(rows, b)["macro"],
        "ci95": np.quantile(sims(a) - sims(b), [0.025, 0.975]).tolist(),
    }


def memory(rows, method):
    out = []
    for i in range(3):
        samples = [(r["memory"][method][i]["answer"], r["ref"][i]) for r in rows]
        out.append(
            {
                "n": len(samples),
                "exact": sum(norm(a) == norm(b) for a, b in samples),
                "numbers": sum(
                    bool(digits(b)) and digits(a) == digits(b) for a, b in samples
                ),
                "with_numbers": sum(bool(digits(b)) for a, b in samples),
                "unknown": sum(norm(a) == "Unknown" for a, b in samples),
                "gold_unknown": sum(norm(b) == "Unknown" for a, b in samples),
            }
        )
    return out


def evaluate(rows):
    info = {}
    info["all"] = {k: metrics(rows, k) for k in rows[0]["diagnosis"]}
    info["comparison"] = {
        a + " minus " + b: compare(rows, a, b)
        for v in ("prefix", "strict")
        for a, b in [
            (v + "_joint", "released"),
            (v + "_joint", v + "_stats"),
            (v + "_joint", v + "_contrast"),
            (v + "_contrast", v + "_math"),
            (v + "_math", v + "_behavior"),
            (v + "_stats", v + "_item"),
        ]
    }
    info["memory"] = {k: memory(rows, k) for k in rows[0]["memory"]}
    info["subset"] = {}
    for name, cond in [
        ("unseen", lambda r: not r["seen"]),
        ("no_ties", lambda r: r["n"] == 199),
        ("math", lambda r: r["math"]),
        ("ties", lambda r: r["n"] < 199),
    ]:
        ix = [r for r in rows if cond(r)]
        info["subset"][name] = {
            k: metrics(ix, k)
            for k in (
                "released",
                "prefix_joint",
                "strict_joint",
                "strict_stats",
                "prefix_stats",
            )
        }
    loc = [r for r in rows if r["anchored"]]
    info["q1"] = {
        "anchored": len(loc),
        "joint": sum(r["locator_joint"] for r in loc),
        "separate": sum(r["locator_separate"] for r in loc),
    }
    # Same question, different student. Rotate precomputed scores only, never give another student's history to the model.
    group = defaultdict(list)
    for r in rows:
        group[r["qid"]].append(r)
    for v in ("strict", "prefix"):
        sub = []
        for block in group.values():
            if len(block) < 2:
                continue
            block = sorted(block, key=lambda r: r["id"])
            for i, r in enumerate(block):
                alt = block[(i + 1) % len(block)]
                assert alt["id"] != r["id"]
                r[v + "_donor"] = alt["id"]
                for a in ("stats", "joint", "item"):
                    k = v + "_" + a
                    r["diagnosis"][k + "_other"] = alt["diagnosis"][k]
                sub.append(r)
        info[v + "_personal"] = {
            k: compare(sub, k, k + "_other")
            for k in (v + "_item", v + "_stats", v + "_joint")
        }
        info[v + "_paired"] = {
            k: metrics(sub, k)
            for k in (
                v + "_stats",
                v + "_stats_other",
                v + "_joint",
                v + "_joint_other",
            )
        }
    return info


def run(out, fit):
    assert (fit / "status").read_text() == "complete"
    pred = fit / "predictions.jsonl"
    assert sha(pred) == json.loads((fit / "receipt.json").read_text())["digest"]
    sample = list(read(fit / "samples.jsonl"))
    seen = {r["cluster"] for r in sample[:420]}
    raw = list(read(pred))
    assert len(raw) == 280
    oldd = root / "harness_release_20261216_r2/paired.jsonl"
    oldm = root / "harness_memory_20261216_r4/paired.jsonl"
    write(
        out / "config.json",
        {
            "inputs": {str(p): sha(p) for p in [pred, oldd, oldm]},
            "labels": LABELS,
            "api": 0,
            "bootstrap": 5000,
            "seed": 42,
        },
    )
    prev = {r["id"]: r for r in read(oldd) if "gold" in r}
    mem = {r["id"]: r for r in read(oldm)}
    prompts = [*source("stage2"), *source("dev_prompts")]
    refs = [*source("stage2"), *source("dev_references")]
    for r, t, p in zip(raw, refs, prompts, strict=True):
        key = r["id"]
        old = prev[key]
        assert key == t["sample_id"] == p["sample_id"]
        d, g = truth(t)
        assert (
            old["qid"] == r["qid"]
            and old["gold"] == d
            and mem[key]["ref"] == g
            and r["qs"] == mem[key]["q"]
        )
        r.update(gold=d, ref=g, seen=r["cluster"] in seen)
        r["diagnosis"].update(
            {k: old[k] for k in ("old", "released", "prefix", "strict")}
        )
        r["memory"]["released"] = [{"answer": a} for a in mem[key]["after"]]
        h, c, qs = feat.unpack(p["messages"][1]["content"])
        anchor = feat.ids(qs[0])
        ev = h + [c]
        r["anchored"] = len(anchor) == 1 and sum(e["qid"] == anchor[0] for e in ev) == 1
        for k in ("joint", "separate"):
            r["locator_" + k] = (
                r["anchored"] and ev[r["memory"][k][0]["top"] - 1]["qid"] == anchor[0]
            )
    info = {}
    for name in ("stage2", "dev"):
        rows = [r for r in raw if r["split"] == name]
        assert len(rows) == 140
        info[name] = evaluate(rows)
        print(
            name,
            [
                (k, v["correct"], round(v["macro"], 4))
                for k, v in info[name]["all"].items()
            ],
        )
        print(info[name]["memory"])
    write(out / "metrics.json", info)
    lines(out / "paired.jsonl", raw)


if __name__ == "__main__":
    out, fit = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out)
    try:
        run(out, fit)
        (out / "status").write_text("complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
