"""Screen reviewed Silver diagnoses against a frozen Gold-only history router on CPU."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.experiments.study_cards import matrix_router as mr

qp, tb = mr.qp, mr.tb


def run(out, router):
    out.mkdir(parents=True, exist_ok=False)
    src = tb.offline.SOURCE
    tb.data.verify(src)
    train, stage, dev = [
        tb.data.read_jsonl(src / name)
        for name in ("sft_memory_first.jsonl", "stage2.jsonl", tb.data.DEV_PROMPTS)
    ]
    ids = tb.data.read_json(tb.OLD / "selection.json")["weak_ids"]
    silver = {
        r["provenance"]["longtutor_key"]: r
        for r in tb.data.read_jsonl(tb.cc.SILVER / "usable507.jsonl")
    }
    weak = [dict(silver[k], sample_id=k) for k in ids]
    if (
        len(ids) != 305
        or len(set(ids)) != 305
        or any(tb.data.overlaps(weak, train + stage + dev).values())
    ):
        raise ValueError("Weak-label isolation failed")
    if any(tb.data.overlaps(train, stage + dev).values()) or any(
        tb.data.overlaps(stage, dev).values()
    ):
        raise ValueError("Evaluation panels overlap")
    rows = train + weak + stage + dev
    # Only the old ten statistical features and current stem enter the fallback.
    X = np.array([qp.vector(r)[0][:11] for r in rows], dtype=object)
    values = np.asarray([mr.numeric(row) for row in X])
    y = np.asarray(
        [tb.data.assistant_target(r)["diagnosis"] for r in train]
        + [r["teacher_privileged"]["diagnosis"] for r in weak]
    )
    spec = tb.data.read_json(router / "selection.json")
    if spec["primary"] != "base":
        raise ValueError("Expected baseline history router")
    rule = spec["arms"]["base"]["best"]
    indexed = {r["id"]: r for r in tb.data.read_jsonl(mr.SOURCE / "oof.jsonl")}
    folds = np.asarray([indexed[r["sample_id"]]["fold"] for r in train])
    ix = np.arange(len(train))
    weak_ix = np.arange(len(train), len(y))

    def readout(model, tree, indices):
        fallback = model.predict(X[indices]).astype(object)
        if rule["mode"] == "original":
            return fallback
        return mr.gated(
            tree, values[indices], fallback, rule["confidence"], rule["mode"]
        )

    def fit_fold(a, b, w):
        model = tb.cc.fit(("logistic", "base", w, 1.0), X, y, a, weak_ix, 10)
        tree = (
            mr.fit_tree(values[a], y[a], rule["depth"], rule["leaf"])
            if rule["depth"]
            else None
        )
        return model, readout(model, tree, b)

    grid = []
    for weight in (0, 0.2, 0.5, 1.0):
        predictions = np.empty(len(train), dtype=object)
        for f in range(5):
            a, b = ix[folds != f], ix[folds == f]
            _, predictions[b] = fit_fold(a, b, weight)
        score = tb.offline.summary(y[ix], predictions.tolist())
        grid.append(
            {
                "weight": weight,
                "correct": score["correct"],
                "macro": score["macro_f1"],
                "transfer": score["classes"][qp.TRANSFER]["correct"],
            }
        )
    control = grid[0]
    best = max(
        (
            v
            for v in grid
            if v["macro"] >= control["macro"] and v["transfer"] >= control["transfer"]
        ),
        key=lambda v: (v["correct"], v["macro"]),
    )
    tb.data.write_json(
        out / "selection.json",
        {
            "weak_ids": ids,
            "grid": grid,
            "chosen": best,
            "stage_gate": "strictly more correct, non-decreasing macro-F1 versus matched frozen base",
        },
    )
    stage_ix = np.arange(len(y), len(y) + len(stage))
    _, before = fit_fold(ix, stage_ix, 0)
    model, after = fit_fold(ix, stage_ix, best["weight"])
    prior = tb.data.read_jsonl(router / "predictions_before_labels.jsonl")
    if [r["id"] for r in prior] != [
        r["sample_id"] for r in stage + dev
    ] or before.tolist() != [r["base_selected"] for r in prior[: len(stage)]]:
        raise ValueError("Control did not reproduce on stage")
    tb.data.write_rows(
        out / "stage_before_labels.jsonl",
        [
            {"id": r["sample_id"], "control": b, "prediction": p}
            for r, b, p in zip(stage, before, after, strict=True)
        ],
    )
    g = [tb.data.assistant_target(r)["diagnosis"] for r in stage]
    base = tb.offline.summary(g, before.tolist())
    score = tb.offline.summary(g, after.tolist())
    passed = (
        score["correct"] > base["correct"] and score["macro_f1"] >= base["macro_f1"]
    )
    report = {"stage_control": base, "stage_selected": score, "evaluate_dev": passed}
    if passed:
        joblib.dump(model, out / "silver_fallback.joblib")
        tree = joblib.load(router / "base_tree.joblib") if rule["depth"] else None
        b = np.arange(stage_ix[-1] + 1, len(rows))
        pred = readout(model, tree, b)
        tb.data.write_rows(
            out / "dev_before_labels.jsonl",
            [
                {"id": r["sample_id"], "prediction": p}
                for r, p in zip(dev, pred, strict=True)
            ],
        )
        refs = {
            r["sample_id"]: r["target"]["diagnosis"]
            for r in tb.data.read_jsonl(src / tb.data.DEV_REFERENCES)
        }
        dg = [refs[r["sample_id"]] for r in dev]
        report["dev"] = tb.offline.summary(dg, pred.tolist())
        report["paired"] = tb.baseline_summary.paired_delta(
            [tb.data.group_metadata(r)["qid"] for r in dev],
            dg,
            [r["base_selected"] for r in prior[len(stage) :]],
            pred.tolist(),
        )
    tb.data.write_json(out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("router", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out, args.router)
