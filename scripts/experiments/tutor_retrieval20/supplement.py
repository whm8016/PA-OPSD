"""Post-lock descriptive checks, frozen retrieval outputs only."""

import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from ..dk_teacher128 import dump, lines, read, rows, sha
from . import METHODS, SPLITS, STATIC
from .__main__ import log, stage, verify
from .ranking import load_projected, parse_history
from .scoring import hit


def differences(data, method, control, k):
    # Paired question-cluster bootstrap of the person-weighted contrast.
    labels = sorted({x["current"] for x in data})
    delta = []
    units = []
    for x in data:
        a = hit(x, method, k)
        b = hit(x, control, k)
        delta.append([int(a[key]) - int(b[key]) for key in ("any_new", "first_hit")])
        units.append(labels.index(x["current"]))
    y = np.array(delta)
    count = np.bincount(units)
    totals = np.array([y[np.array(units) == i].sum(axis=0) for i in range(len(labels))])
    idx = np.random.default_rng(42).multinomial(
        len(labels), [1 / len(labels)] * len(labels), size=5000
    )
    draw = (idx @ totals) / (idx @ count[:, None])
    lo, hi = np.quantile(draw, [0.025, 0.975], axis=0)
    return {
        name: {
            "net_people": int(y[:, i].sum()),
            "positive": int((y[:, i] > 0).sum()),
            "negative": int((y[:, i] < 0).sum()),
            "difference": float(y[:, i].mean()),
            "ci95": [float(lo[i]), float(hi[i])],
        }
        for i, name in enumerate(("new_per_person", "first_per_person"))
    }


def run(dest, frozen, score):
    dest.mkdir(parents=True, exist_ok=False)
    log(dest, "begin", rank=frozen.name, score=score.name)
    data = verify(frozen)
    receipt = read(score / "verified.json")
    assert receipt["passed"] and receipt["rank_sha"] == sha(frozen / "frozen.json")
    assert all(sha(score / k) == h for k, h in receipt["files"].items())
    shutil.copyfile(Path(__file__), dest / "supplement.py")
    summary = {}
    for split in SPLITS:
        ds = rows(score / (split + ".jsonl"))
        assert [x["id"] for x in ds] == [x["id"] for x in data[split]]
        swaps = {}
        for k in (1, 2):
            shifts = Counter()
            for x in data[split]:
                a = x["ranking"]["formula"][:k]
                b = x["ranking"]["alternating"][:k]
                if a != b:
                    shifts["order_or_set"] += 1
                    shifts["only_order" if set(a) == set(b) else "set_changed"] += 1
            swaps[str(k)] = dict(shifts)
        summary[split] = {
            "rows": len(ds),
            "questions": len({x["current"] for x in ds}),
            "methods": {
                m + "_vs_" + c: {str(k): differences(ds, m, c, k) for k in (1, 2)}
                for m, c in (
                    ("alternating", "recent"),
                    ("alternating", "tags"),
                    ("formula", "alternating"),
                )
            },
            "formula_changes": swaps,
            "strict_nonunique_removed": [
                {
                    "ordinal": x["ordinal"],
                    "qid": q,
                    "card": q in x["visible"],
                    "attempts": x["info"][q]["all_count"],
                }
                for x in ds
                for q in x["visible"] + x["older"]
                if not x["any_singleton"] and x["info"][q]["all_count"] > 1
            ],
        }
    items = {x["question_id"]: x["math"] for x in rows(STATIC)}
    examples = []
    scored = rows(score / "fit.jsonl")
    for i, (uid, raw, _) in enumerate(load_projected("fit"), 1):
        if i not in (26, 31, 57):
            continue
        now, h = parse_history(raw)
        x = scored[i - 1]
        assert uid == x["id"]

        def meta(q, items=items):
            v = items[q]
            return (
                {
                    k: v[k]
                    for k in ("op", "relation", "condition", "goal_key", "expression")
                }
                if v
                else None
            )

        qs = {}
        for name in METHODS:
            r = x["top"][name][0]
            q, body, t, y = h[r["chosen"]["position"] - 1]
            assert q == r["id"] and datetime.fromisoformat(t) < datetime.fromisoformat(
                x["cutoff"]
            )
            qs.setdefault(
                q,
                {
                    "metadata": meta(q),
                    "body": body,
                    "result": y,
                    "time": t,
                    "methods": [],
                    "scores": r["score"],
                },
            )["methods"].append(name)
        examples.append(
            {
                "ordinal": i,
                "qid": x["current"],
                "text": now,
                "metadata": meta(x["current"]),
                "card": x["card"],
                "strict_omissions": x["older"],
                "same_time_only": x["tie_only"],
                "retrieved": qs,
            }
        )
    assert len(examples) == 3
    lines(dest / "examples.jsonl", examples)
    dump(dest / "summary.json", summary)
    dump(
        dest / "receipt.json",
        {
            "phase": "post-lock secondary, illustrative training examples",
            "seed": 42,
            "reps": 5000,
            "resample": "current question, person-weighted",
            "rank": sha(frozen / "frozen.json"),
            "score": sha(score / "verified.json"),
            "api": 0,
            "training": 0,
            "files": {
                p.name: sha(p) for p in dest.iterdir() if p.name != "status.jsonl"
            },
        },
    )
    log(dest, "complete")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(*(stage(name) for name in sys.argv[1:]))
