"""Test whether the current item's difficulty relative to prior successes helps diagnosis."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.experiments.study_cards import matrix_router as mr

qp, tb = mr.qp, mr.tb
COLS = [
    "current_difficulty",
    "current_minus_median_solved",
    "current_minus_highest_solved",
    "current_minus_latest_solved",
    "current_minus_median_failed",
    "fraction_solved_at_least_as_hard",
]


def vector(row, snapshots):
    current, history = tb.cc.unpack(row)
    vals = qp.vector(row)[0][:11]
    meta = tb.fields(current)
    targets = set(meta["concepts"])
    difficulty, exposures = snapshots[tb.cc.month(current)]

    def level(item):
        qid = int(item["qid"])
        return difficulty[qid] if qid < len(exposures) and exposures[qid] else np.nan

    target = level(meta)
    solved, failed = [], []
    for text in history:
        past = tb.fields(text)
        if past["date"] > meta["date"]:
            raise ValueError("Invalid time boundary")
        # Additional evidence uses strictly earlier attempts, even for official-prefix baseline.
        if past["date"] == meta["date"] or not targets.intersection(past["concepts"]):
            continue
        val = level(past)
        if np.isfinite(val):
            (solved if past["result"] == "正确" else failed).append(val)
    solved = np.asarray(solved)
    return [
        *vals,
        target,
        target - np.median(solved) if len(solved) else np.nan,
        target - solved.max() if len(solved) else np.nan,
        target - solved[-1] if len(solved) else np.nan,
        target - np.median(failed) if failed else np.nan,
        np.mean(solved >= target) if len(solved) and np.isfinite(target) else np.nan,
    ]


def run(out, router):
    out.mkdir(parents=True, exist_ok=False)
    src = tb.offline.SOURCE
    tb.data.verify(src)
    train, stage, dev = [
        tb.data.read_jsonl(src / f)
        for f in ("sft_memory_first.jsonl", "stage2.jsonl", tb.data.DEV_PROMPTS)
    ]
    if any(tb.data.overlaps(train, stage + dev).values()) or any(
        tb.data.overlaps(stage, dev).values()
    ):
        raise ValueError("Panel overlap")
    rows = train + stage + dev
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != 700 or (len(train), len(stage), len(dev)) != (420, 140, 140):
        raise ValueError("Wrong panel")
    snapfile = tb.OLD / "irt.joblib"
    snapsha = tb.data.digest(snapfile)
    if snapsha != tb.data.read_json(tb.OLD / "report.json")["hashes"]["irt.joblib"]:
        raise ValueError("Snapshot mismatch")
    snapshots = joblib.load(snapfile)
    x = np.array([vector(r, snapshots) for r in rows], dtype=object)
    values = np.array([mr.numeric(v) for v in x])
    y = np.asarray([tb.data.assistant_target(r)["diagnosis"] for r in train])
    spec = tb.data.read_json(router / "selection.json")
    chosen = spec["arms"]["base"]["best"]
    if spec["primary"] != "base" or chosen["depth"] <= 0:
        raise ValueError("Wrong incumbent router")
    oof = {r["id"]: r for r in tb.data.read_jsonl(mr.SOURCE / "oof.jsonl")}
    fold = np.array([oof[k]["fold"] for k in ids[:420]])

    def predict(a, b, w, c):
        m = tb.model_fit(x, y, a, w, c)
        tree = mr.fit_tree(values[a], y[a], chosen["depth"], chosen["leaf"])
        return m, mr.gated(
            tree,
            values[b],
            m.predict(x[b]).astype(object),
            chosen["confidence"],
            chosen["mode"],
        )

    grid = []
    for w, c in [(10, 1.0)] + [
        (width, reg) for width in (11, 16) for reg in (0.25, 1.0, 4.0)
    ]:
        p = np.empty(len(y), dtype=object)
        for f in range(5):
            a, b = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            _, p[b] = predict(a, b, w, c)
        s = tb.offline.summary(y, p.tolist())
        grid.append(
            {
                "width": w,
                "c": c,
                "hits": s["correct"],
                "macro": s["macro_f1"],
                "transfer": s["classes"][qp.TRANSFER]["correct"],
            }
        )
    control = grid[0]
    assert (
        control["hits"] == chosen["hits"]
        and abs(control["macro"] - chosen["macro"]) < 1e-8
    )
    best = max(
        (
            v
            for v in grid
            if v["macro"] >= control["macro"] and v["transfer"] >= control["transfer"]
        ),
        key=lambda v: (v["hits"], v["macro"]),
    )
    tb.data.write_json(
        out / "selection.json",
        {
            "grid": grid,
            "selected": best,
            "extra_columns": COLS,
            "irt_sha256": snapsha,
            "stage_gate": "strictly higher correct and non-decreasing macro before dev",
            "current_difficulty_known": int(np.isfinite(x[:, 11].astype(float)).sum()),
        },
    )
    ix = np.arange(420)
    prior = tb.data.read_jsonl(router / "predictions_before_labels.jsonl")
    if ids[420:] != [r["id"] for r in prior]:
        raise ValueError("Mismatched frozen controls")

    def panel(name, b):
        model, p = predict(ix, b, best["width"], best["c"])
        old = [prior[i - 420]["base_selected"] for i in b]
        tb.data.write_rows(
            out / (name + "_before_labels.jsonl"),
            [
                {"id": ids[i], "before": j, "after": k}
                for i, j, k in zip(b, old, p, strict=True)
            ],
        )
        return model, p.tolist(), old

    _, p, old = panel("stage", np.arange(420, 560))
    g = [tb.data.assistant_target(r)["diagnosis"] for r in stage]
    old_score = tb.offline.summary(g, old)
    stage_score = tb.offline.summary(g, p)
    passed = (
        stage_score["correct"] > old_score["correct"]
        and stage_score["macro_f1"] >= old_score["macro_f1"]
    )
    report = {
        "stage_control": old_score,
        "stage_selected": stage_score,
        "evaluate_dev": passed,
    }
    if passed:
        model, p, old = panel("dev", np.arange(560, 700))
        joblib.dump(model, out / "fallback.joblib")
        refs = {
            r["sample_id"]: r["target"]["diagnosis"]
            for r in tb.data.read_jsonl(src / tb.data.DEV_REFERENCES)
        }
        g = [refs[k] for k in ids[560:]]
        report["dev"] = tb.offline.summary(g, p)
        report["paired"] = tb.baseline_summary.paired_delta(
            [tb.data.group_metadata(r)["qid"] for r in dev], g, old, p
        )
    tb.data.write_json(out / "summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("router", type=Path)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.out, args.router)
