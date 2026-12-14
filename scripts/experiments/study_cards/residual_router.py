"""Fit the fallback on the cases the learned history gate actually passes to it."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.experiments.study_cards import matrix_router as mr

tb, qp = mr.tb, mr.qp


def train_fallback(x, y, indices, fixed, retain, balance):
    weights = np.where(fixed, retain, 1.0)
    take = weights > 0
    idx = indices[take]
    weights = weights[take]
    total = weights.sum()
    for label in np.unique(y[idx]):
        matches = y[idx] == label
        weights[matches] *= (
            total / (len(tb.cc.LABELS) * weights[matches].sum())
        ) ** balance
    weights *= len(idx) / weights.sum()
    model = tb.cc.estimator(("logistic", "base", 0, 1.0), 10, 10)
    return model.fit(x[idx], y[idx], logisticregression__sample_weight=weights)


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
        raise ValueError("Overlapping panels")
    rows = train + stage + dev
    ids = [r["sample_id"] for r in rows]
    if (len(train), len(stage), len(dev), len(set(ids))) != (420, 140, 140, 700):
        raise ValueError("Mismatched panels")
    y = np.asarray([tb.data.assistant_target(r)["diagnosis"] for r in train])
    x = np.array([qp.vector(r)[0][:11] for r in rows], dtype=object)
    values = np.array([mr.numeric(row) for row in x])
    spec = tb.data.read_json(router / "selection.json")
    rule = spec["arms"]["base"]["best"]
    if spec["primary"] != "base" or rule["depth"] <= 0:
        raise ValueError("Expected frozen tree router")
    scores = {r["id"]: r for r in tb.data.read_jsonl(mr.SOURCE / "oof.jsonl")}
    fold = np.asarray([scores[k]["fold"] for k in ids[:420]])
    tr = np.arange(420)

    def gate(a, b):
        tree = mr.fit_tree(values[a], y[a], rule["depth"], rule["leaf"])
        missing = np.full(len(b), None, dtype=object)
        return mr.gated(tree, values[b], missing, rule["confidence"], rule["mode"])

    folds = []
    for f in range(5):
        a, b = tr[fold != f], tr[fold == f]
        folds.append((a, b, gate(a, a), gate(a, b)))
    grid = []
    for retain in (1.0, 0.25, 0.0):
        for balance in (1.0, 0.5, 0.0):
            predictions = np.empty(420, dtype=object)
            for a, b, training_gate, test_gate in folds:
                fit = train_fallback(x, y, a, training_gate != None, retain, balance)
                raw = fit.predict(x[b])
                predictions[b] = [
                    g if g is not None else pred
                    for g, pred in zip(test_gate, raw, strict=True)
                ]
            s = tb.offline.summary(y, predictions.tolist())
            grid.append(
                {
                    "retain": retain,
                    "balance": balance,
                    "hits": s["correct"],
                    "macro": s["macro_f1"],
                    "transfer": s["classes"][qp.TRANSFER]["correct"],
                }
            )
    base = grid[0]
    if base["hits"] != rule["hits"] or abs(base["macro"] - rule["macro"]) > 1e-8:
        raise ValueError("OOF control does not reproduce")
    chosen = max(
        (
            v
            for v in grid
            if v["macro"] >= base["macro"] and v["transfer"] >= base["transfer"]
        ),
        key=lambda v: (v["hits"], v["macro"]),
    )
    tb.data.write_json(
        out / "selection.json",
        {
            "grid": grid,
            "best": chosen,
            "stage_gate": "strictly more correct and non-decreasing macro versus frozen 111",
        },
    )
    model = train_fallback(
        x, y, tr, gate(tr, tr) != None, chosen["retain"], chosen["balance"]
    )
    previous = tb.data.read_jsonl(router / "predictions_before_labels.jsonl")
    assert [r["id"] for r in previous] == ids[420:]

    def panel(name, ix):
        g = gate(tr, ix)
        pred = [
            v if v is not None else p
            for v, p in zip(g, model.predict(x[ix]), strict=True)
        ]
        old = [previous[i - 420]["base_selected"] for i in ix]
        tb.data.write_rows(
            out / (name + "_before_labels.jsonl"),
            [
                {"id": ids[i], "control": b, "prediction": p}
                for i, b, p in zip(ix, old, pred, strict=True)
            ],
        )
        return pred, old

    pred, old = panel("stage", np.arange(420, 560))
    gold = [tb.data.assistant_target(r)["diagnosis"] for r in stage]
    before = tb.offline.summary(gold, old)
    after = tb.offline.summary(gold, pred)
    passed = (
        after["correct"] > before["correct"] and after["macro_f1"] >= before["macro_f1"]
    )
    report = {"stage_control": before, "stage_selected": after, "evaluate_dev": passed}
    if passed:
        joblib.dump(model, out / "fallback.joblib")
        pred, old = panel("dev", np.arange(560, 700))
        refs = {
            r["sample_id"]: r["target"]["diagnosis"]
            for r in tb.data.read_jsonl(src / tb.data.DEV_REFERENCES)
        }
        gold = [refs[k] for k in ids[560:]]
        report["dev"] = tb.offline.summary(gold, pred)
        report["paired"] = tb.baseline_summary.paired_delta(
            [tb.data.group_metadata(r)["qid"] for r in dev], gold, old, pred
        )
    tb.data.write_json(out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("router", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out, args.router)
