"""Price a 50% transfer-recall target using frozen training OOF margins."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.experiments.study_cards import question_pairs as qp


def half_recall_cutoff(margins, positive):
    scores = np.sort(np.asarray(margins)[positive])[::-1]
    if not len(scores):
        raise ValueError("No training examples of transfer deficit")
    return float(scores[(len(scores) - 1) // 2])


def predict(model, X, cutoff):
    logits = model.decision_function(X)
    others = model.classes_ != qp.TRANSFER
    rival_scores = logits[:, others]
    rival = model.classes_[others][rival_scores.argmax(axis=1)]
    margin = logits[:, ~others].ravel() - rival_scores.max(axis=1)
    return np.where(margin >= cutoff, qp.TRANSFER, rival), margin


def run(source, out):
    out.mkdir(parents=True, exist_ok=False)
    data = qp.tb.data
    oof = data.read_jsonl(source / "oof.jsonl")
    src = qp.tb.offline.SOURCE
    train = data.read_jsonl(src / "sft_memory_first.jsonl")
    expected = {r["sample_id"]: data.assistant_target(r)["diagnosis"] for r in train}
    assert (
        len(oof) == len(expected) == 420
        and {r["id"]: r["gold"] for r in oof} == expected
    )
    positive = np.array([r["gold"] == qp.TRANSFER for r in oof])
    settings = {}
    for arm in ("base", "pair"):
        margins = np.array([r["transfer_margins"][arm] for r in oof])
        cutoff = half_recall_cutoff(margins, positive)
        pred = margins >= cutoff
        settings[arm] = {
            "margin_cutoff": cutoff,
            "train_support": int(positive.sum()),
            "oof_tp": int(sum(pred & positive)),
            "oof_fp": int(sum(pred & ~positive)),
            "model_sha256": data.digest(source / (arm + ".joblib")),
        }
    data.write_json(out / "settings.json", settings)
    dev = data.read_jsonl(src / data.DEV_PROMPTS)
    X = np.array([qp.vector(r)[0] for r in dev], dtype=object)
    blind = [{"id": r["sample_id"]} for r in dev]
    for arm, setting in settings.items():
        model = joblib.load(source / (arm + ".joblib"))
        labels, margins = predict(model, X, setting["margin_cutoff"])
        standard = model.predict(X)
        for row, p, m, b in zip(blind, labels, margins, standard, strict=True):
            row[arm] = p
            row[arm + "_margin"] = float(m)
            row[arm + "_standard"] = b
    data.write_rows(out / "predictions.jsonl", blind)
    paired = data.read_jsonl(source / "paired.jsonl")
    assert len(paired) == len(blind) == 140 and all(
        a["id"] == b["id"] and all(a[k + "_standard"] == b[k] for k in settings)
        for a, b in zip(blind, paired, strict=True)
    )
    gold = [r["gold"] for r in paired]
    qids = [r["qid"] for r in paired]
    scores = {
        arm: qp.tb.offline.summary(gold, [r[arm] for r in blind]) for arm in settings
    }
    delta = qp.tb.baseline_summary.paired_delta(
        qids, gold, [r["base"] for r in blind], [r["pair"] for r in blind]
    )
    data.write_json(out / "summary.json", {"scores": scores, "matched_delta": delta})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    with threadpool_limits(limits=1):
        args = parser.parse_args()
        run(args.source, args.out)
