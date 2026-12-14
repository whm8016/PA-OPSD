"""Select an interpretable history rule on train420 and freeze two independent readouts."""

import argparse
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from threadpoolctl import threadpool_limits

from scripts.experiments.study_cards import question_pairs as qp

tb = qp.tb
SOURCE = Path("outputs/pa_opsd/question_pairs_20261211_r2")
RECALL = "Recall Failure"
CONCEPT = "Conceptual Gap"
FEATURES = [
    "related_count",
    "correct_count",
    "accuracy",
    "correct_gap_days",
    "recent_gap_days",
    "correct_run",
]


def numeric(vector):
    _, _, _, _, n, right, accuracy, recent, gap, streak, *_ = vector
    return [
        n,
        right,
        -1 if np.isnan(accuracy) else round(accuracy, 2),
        -1 if np.isnan(gap) else np.floor(gap),
        -1 if np.isnan(recent) else np.floor(recent),
        streak,
    ]


def rubric(values, fallback):
    n, _, acc, gap, _, _ = values.T
    pred = fallback.copy()
    pred[(acc > 0.8) & (gap > 4)] = RECALL
    pred[(n == 0) | (acc < 0.5)] = CONCEPT
    return pred


def gated(tree, values, fallback, confidence, mode):
    pred = rubric(values, fallback)
    if tree is None:
        return pred
    probs = tree.predict_proba(values)
    labels = tree.classes_[probs.argmax(axis=1)]
    n, _, acc, gap, _, _ = values.T
    fixed = ((acc > 0.8) & (gap > 4)) | (n == 0) | (acc < 0.5)
    apply = ~fixed & (probs.max(axis=1) >= confidence)
    if mode == "recall_concept":
        apply &= np.isin(labels, [RECALL, CONCEPT])
    pred[apply] = labels[apply]
    return pred


def fit_tree(values, y, depth, leaf):
    return DecisionTreeClassifier(
        max_depth=depth, min_samples_leaf=leaf, random_state=42
    ).fit(values, y)


def select(values, y, folds, fallback):
    candidates = []
    baseline = tb.offline.summary(y, fallback.tolist())

    def record(pred, depth, leaf, confidence, mode):
        s = tb.offline.summary(y, pred.tolist())
        candidates.append(
            {
                "depth": depth,
                "leaf": leaf,
                "confidence": confidence,
                "mode": mode,
                "hits": s["correct"],
                "macro": s["macro_f1"],
                "transfer": s["classes"][qp.TRANSFER]["correct"],
            }
        )

    record(fallback, 0, 0, 0, "original")
    record(rubric(values, fallback), 0, 0, 0, "rubric")
    for depth, leaf in product((2, 3, 4, 5), (8, 16, 32)):
        trees = [(b, fit_tree(values[a], y[a], depth, leaf)) for a, b in folds]
        for conf, mode in product((0.6, 0.75, 0.9), ("recall_concept", "all")):
            pred = fallback.copy()
            for b, tree in trees:
                pred[b] = gated(tree, values[b], fallback[b], conf, mode)
            record(pred, depth, leaf, conf, mode)
    # Prioritize number correct subject to preserving macro-F1 and transfer hits.
    feasible = [
        c
        for c in candidates
        if c["macro"] >= baseline["macro_f1"]
        and c["transfer"] >= baseline["classes"][qp.TRANSFER]["correct"]
    ]
    return max(feasible, key=lambda c: (c["hits"], c["macro"])), candidates


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    src = tb.offline.SOURCE
    tb.data.verify(src)
    train = tb.data.read_jsonl(src / "sft_memory_first.jsonl")
    stage = tb.data.read_jsonl(src / "stage2.jsonl")
    dev = tb.data.read_jsonl(src / tb.data.DEV_PROMPTS)
    for left, right in ((train, stage), (train, dev), (stage, dev)):
        if any(tb.data.overlaps(left, right).values()):
            raise ValueError("Overlapping panels")
    ids = [r["sample_id"] for r in train + stage + dev]
    if (len(train), len(stage), len(dev), len(set(ids))) != (420, 140, 140, 700):
        raise ValueError("Changed panels")
    entries = {r["id"]: r for r in tb.data.read_jsonl(SOURCE / "oof.jsonl")}
    config = tb.data.read_json(SOURCE / "selection.json")
    chosen = config["chosen"]
    vectors = [qp.vector(r)[0] for r in train + stage + dev]
    X = np.asarray(vectors, dtype=object)
    values = np.asarray([numeric(row) for row in vectors], dtype=float)
    y = np.asarray([tb.data.assistant_target(r)["diagnosis"] for r in train])
    fold = np.asarray([entries[k]["fold"] for k in ids[:420]])
    folds = [(np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in range(5)]
    assert list(y) == [entries[k]["gold"] for k in ids[:420]]
    archived = tb.data.read_jsonl(SOURCE / "predictions.jsonl")
    assert ids[560:] == [r["id"] for r in archived]
    readings, selection = {}, {}
    for name, col in (("base", 0), ("pair", chosen)):
        fallback = np.asarray(
            [entries[k]["predictions"][col] for k in ids[:420]], dtype=object
        )
        best, candidates = select(values[:420], y, folds, fallback)
        selection[name] = {"best": best, "grid": candidates}
        tree = (
            fit_tree(values[:420], y, best["depth"], best["leaf"])
            if best["depth"]
            else None
        )
        model = joblib.load(SOURCE / (name + ".joblib"))
        answers = model.predict(X[420:]).astype(object)
        if list(answers[140:]) != [r[name] for r in archived]:
            raise ValueError("Frozen source model does not reproduce all 140 answers")
        readings[name] = answers
        readings[name + "_rubric"] = rubric(values[420:], answers)
        readings[name + "_selected"] = (
            answers.copy()
            if best["mode"] == "original"
            else gated(tree, values[420:], answers, best["confidence"], best["mode"])
        )
        if tree is not None:
            joblib.dump(tree, out / (name + "_tree.joblib"))
            (out / (name + "_tree.txt")).write_text(
                export_text(tree, feature_names=FEATURES), encoding="utf8"
            )
    primary = max(
        selection,
        key=lambda arm: (
            selection[arm]["best"]["hits"],
            selection[arm]["best"]["macro"],
        ),
    )
    tb.data.write_json(
        out / "selection.json",
        {"primary": primary, "arms": selection, "features": FEATURES},
    )
    blinded = [
        {
            "id": k,
            "partition": "stage" if i < 140 else "dev",
            **{arm: v[i] for arm, v in readings.items()},
        }
        for i, k in enumerate(ids[420:])
    ]
    tb.data.write_rows(out / "predictions_before_labels.jsonl", blinded)
    refs = {
        r["sample_id"]: r["target"]["diagnosis"]
        for r in tb.data.read_jsonl(src / tb.data.DEV_REFERENCES)
    }
    truths = [tb.data.assistant_target(r)["diagnosis"] for r in stage] + [
        refs[k] for k in ids[560:]
    ]
    qids = [tb.data.group_metadata(r)["qid"] for r in stage + dev]
    tb.data.write_rows(
        out / "paired.jsonl",
        [dict(r, gold=g, qid=q) for r, g, q in zip(blinded, truths, qids, strict=True)],
    )
    report = {}
    for panel, sl in (("stage", slice(0, 140)), ("dev", slice(140, None))):
        g = truths[sl]
        report[panel] = {
            arm: tb.offline.summary(g, v[sl].tolist()) for arm, v in readings.items()
        }
        report[panel]["primary_vs_base"] = tb.baseline_summary.paired_delta(
            qids[sl], g, readings["base"][sl], readings[primary + "_selected"][sl]
        )
    tb.data.write_json(out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out)
