"""First uninterrupted bracket citation. Analyse everyone including abstentions."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ..harness.cross_scores import exact
from .prepare import NAMES, load, read, sha, write


def classify(info, k, text):
    match = re.search(r"\[(\d+)\]", text)
    ref = match[1] if match else None
    if ref is None:
        return "none", None
    if ref == info["current"][k]:
        return "current", ref
    by_shown = {v: s for s, v in info["map"].items()} if k != "R" else {}
    back = by_shown.get(ref, ref)
    if k != "R" and ref in info["map"]:
        return "outside", ref
    if back == info["success"]:
        return "good", back
    if back == info["wrong"]:
        return "wrong", back
    if back in info["good"]:
        return "other_good", back
    if back in info["bad"]:
        return "other_wrong", back
    if info["old_q_on_card"] and back == info["qid"]:
        return "prior_same", back
    return "outside", ref


def event(r, k):
    v = r[k]["type"]
    return {
        "target": int(v == "good") - int(v == "wrong"),
        "good": int(v == "good"),
        "wrong": int(v == "wrong"),
        "any_good": int(v in ("good", "other_good")),
        "any_wrong": int(v in ("wrong", "other_wrong")),
        "other": int(v.startswith("other_")),
        "none": int(v == "none"),
        "outside": int(v == "outside"),
        "current": int(v == "current"),
        "words": r[k]["length"],
    }


def summarize(rows):
    q, j = np.unique([r["qid"] for r in rows], return_inverse=True)
    m = len(q)
    w = np.random.default_rng(42).multinomial(m, [1 / m] * m, size=10000)
    den = np.bincount(j)
    keys = list(event(rows[0], "G"))
    z = {k: np.array([list(event(r, k).values()) for r in rows], int) for k in NAMES}

    def report(x, unit):
        s = np.zeros((m, len(keys)), int)
        np.add.at(s, j, x)
        boot = (w @ s) / (w @ den)[:, None] / unit
        ci = np.quantile(boot, [0.025, 0.975], axis=0)
        result = {}
        for i, k in enumerate(keys):
            result[k] = {
                "mean": float(np.mean(x[:, i]) / unit),
                "equal_q": float(np.mean(s[:, i] / den) / unit),
                "ci": ci[:, i].tolist(),
                "sum": float(x[:, i].sum() / unit),
                "wtl": [int(np.sum(np.sign(x[:, i]) == t)) for t in (1, 0, -1)],
            }
            if k in ("target", "any_good", "any_wrong"):
                result[k]["p"] = exact(s[:, i].tolist())
        return result

    return {
        "n": len(rows),
        "clusters": m,
        "primary": report(z["G"] - z["W"], 2)["target"],
        "counts": {k: dict(Counter(r[k]["type"] for r in rows)) for k in NAMES},
        "transition": dict(
            Counter(r["W"]["type"] + "->" + r["G"]["type"] for r in rows)
        ),
        "contrasts": {
            a + "-" + b: report(z[a] - z[b], 1)
            for a, b in ("GW", "GR", "GN", "NW", "WR", "NR")
        },
        "switches": sum(r["G"]["back"] != r["W"]["back"] for r in rows),
        "same_text": sum(r["G"]["text"] == r["W"]["text"] for r in rows),
    }


def run(root, mode, out):
    assert __debug__ and mode in ("full", "probe")
    v = load(root / mode / "verified.json")
    f = root / mode / "responses.jsonl"
    assert (
        sha(f) == v["hash"]
        and sha(root / "key.jsonl") == load(root / "packet.json")["local"]["key.jsonl"]
    )
    cases = read(root / "key.jsonl")[: v["rows"]]
    out.mkdir()
    table = []
    for index, (r, z) in enumerate(zip(cases, read(f), strict=True)):
        assert z["index"] == index
        row = r.copy()
        for k, p in zip(r["order"], z["answers"], strict=True):
            cat, back = classify(r, k, p["text"])
            row[k] = {
                "type": cat,
                "back": back,
                "text": p["text"],
                "length": len(p["tokens"]),
                "reason": p["reason"],
            }
        table.append(row)
    write(out / "paired.jsonl", table)
    groups = {
        "all": table,
        "no_image": [r for r in table if r["no_image"]],
        "with_image": [r for r in table if not r["no_image"]],
        "original": [r for r in table if not r["reverse"]],
        "swapped": [r for r in table if r["reverse"]],
        "good_lower": [r for r in table if r["low"]],
        "good_higher": [r for r in table if not r["low"]],
    }
    summary = {k: summarize(g) for k, g in groups.items() if g}
    summary["binding"] = {
        "inputs": v["hash"],
        "code": sha(Path(__file__)),
        "seed": 42,
        "n_resamples": 10000,
        "mode": mode,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), "utf8"
    )
    print(mode, summary["all"]["primary"], summary["all"]["counts"])


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
