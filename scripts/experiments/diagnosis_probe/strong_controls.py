"""Reproduce statistical diagnosis controls and blind the archived official responses."""

import argparse
import random
from pathlib import Path
from statistics import mean

from scripts.experiments.action_distillation.analyze import DIMENSIONS, pair
from scripts.experiments.diagnosis_probe import (
    baseline,
    baseline_summary,
    evidence_sft,
    offline,
)
from scripts.experiments.gold_evidence_first import data
from scripts.experiments.longtutor_reeval import run as official


def statistical_controls(source, out):
    refs, _ = offline.verified_refs(baseline.PROBE / "deploy")
    stage = [r for r in refs if r["split"] == "stage2"]
    dev = [r for r in refs if r["split"] == "dev"]
    first = []
    for row in data.read_jsonl(source / "sft_memory_first.jsonl"):
        history, question = evidence_sft.visible(row)
        first.append(
            {
                "sample_id": row["sample_id"],
                "gold": data.assistant_target(row)["diagnosis"],
                "statistics": offline.history_statistics(history, question),
            }
        )
    names = list(stage[0]["statistics"])

    def matrix(rows):
        return [[row["statistics"][k] for k in names] for row in rows]

    labels = [row["gold"] for row in dev]
    qids = {
        r["sample_id"]: data.group_metadata(r)["qid"]
        for r in data.read_jsonl(source / data.DEV_PROMPTS)
    }
    clusters = [qids[r["sample_id"]] for r in dev]
    predictions, report = {}, {}
    for name, train in [
        ("stage2_140", stage),
        ("sft_420", first),
        ("all_560", first + stage),
    ]:
        model = offline.fit_logistic(matrix(train), [row["gold"] for row in train])
        values = model.predict(matrix(dev)).tolist()
        predictions[name] = values
        report[name] = offline.summary(labels, values)
    for name in ("sft_420", "all_560"):
        report[name]["delta_vs_stage2"] = baseline_summary.paired_delta(
            clusters, labels, predictions["stage2_140"], predictions[name]
        )
    data.write_rows(
        out / "classifier_dev.jsonl",
        (
            {
                **r,
                "qid": clusters[i],
                "predictions": {name: p[i] for name, p in predictions.items()},
            }
            for i, r in enumerate(dev)
        ),
    )
    data.write_rows(out / "classifier_fit_features.jsonl", first + stage)
    import sklearn

    data.write_json(
        out / "classifier_summary.json",
        {**report, "sklearn": sklearn.__version__, "features": names},
    )


def reason_information(source, out):
    """How much diagnostic signal survives in the facts supervised in the history arm?"""
    import numpy as np

    ref = {
        r["sample_id"]: r["target"]["diagnosis"]
        for r in data.read_jsonl(source / data.DEV_REFERENCES)
    }
    train = data.read_jsonl(source / "sft_memory_first.jsonl")
    dev = data.read_jsonl(source / data.DEV_PROMPTS)
    facts = []
    for row in [*train, *dev]:
        history, current = evidence_sft.visible(row)
        _, positions = evidence_sft.reasons(history, current)
        outcomes = [offline.fields(history[p])["result"] for p in positions]
        facts.append(
            [
                len(positions),
                *(int(v == "正确") for v in reversed(outcomes)),
                *([None] * (2 - len(positions))),
            ]
        )
    train_gold = [data.assistant_target(row)["diagnosis"] for row in train]
    dev_gold = [ref[row["sample_id"]] for row in dev]
    preds, scores = {}, {}
    matrix = np.asarray(facts, dtype=float)
    count_and_masks = matrix.copy()
    count_and_masks[:, 1:] = np.where(np.isnan(matrix[:, 1:]), np.nan, 0.0)
    for name, x in [
        ("count_only", matrix[:, :1]),
        ("count_and_masks", count_and_masks),
        ("count_and_two_outcomes", matrix),
    ]:
        model = offline.fit_logistic(x[: len(train)], train_gold)
        preds[name] = model.predict(x[len(train) :]).tolist()
        scores[name] = offline.summary(dev_gold, preds[name])
    data.write_rows(
        out / "reason_fact_dev.jsonl",
        (
            {
                "sample_id": r["sample_id"],
                "gold": dev_gold[i],
                "facts": f,
                "prediction": {k: v[i] for k, v in preds.items()},
            }
            for i, (r, f) in enumerate(zip(dev, facts[len(train) :], strict=True))
        ),
    )
    data.write_json(out / "reason_fact_summary.json", scores)


def archived_comparison(source, out):
    archive = baseline.OLD_OFFICIAL
    bundle = archive / "bundle"
    manifest = official.verify_bundle(bundle)
    ids = manifest["ids"]
    inputs = official.prediction_rows(bundle / "inputs.jsonl", ids)
    bank = {r["id"]: r["info"] for r in data.read_jsonl(source / data.BANK)}
    expected = data.read_json(archive / "official_comparison.json")["arms"]
    preds, scores = {}, {}
    for arm, path in [("base", bundle / "base.jsonl"), ("sft", archive / "sft.jsonl")]:
        metrics = archive / f"{arm}.metrics.jsonl"
        if any(
            data.digest(p) != expected[arm][k]
            for p, k in [(path, "prediction_sha256"), (metrics, "metrics_sha256")]
        ):
            raise ValueError(f"Archived {arm} results changed")
        preds[arm] = official.prediction_rows(path, ids)
        scores[arm] = official.prediction_rows(metrics, ids)
    rng = random.Random(20261129)
    ids = list(ids)
    rng.shuffle(ids)
    packets, keys, deltas = [], [], []
    for index, key in enumerate(ids, 1):
        sample = inputs[key]
        qid = offline.fields(sample["question_info"])["qid"]
        arms = ["base", "sft"]
        rng.shuffle(arms)
        packets.append(
            {
                "case": index,
                "question": sample["question_info"],
                "history": sample["history_info"][-200:],
                "solution": bank[qid],
                "responses": [preds[a][key]["content"] for a in arms],
            }
        )
        keys.append({"case": index, "sample_id": key, "qid": qid, "arms": arms})
        record = {"sample_id": key, "qid": qid}
        for arm, scored in scores.items():
            row = scored[key]
            vals = row["content_scores"]
            record[arm] = {
                **{f"Q{i}": int(x) for i, x in enumerate(row["memory_correct"], 1)},
                "diagnosis": int(row["diagnosis_correct"]),
                **{d: vals[d] for d in DIMENSIONS},
                "four": mean(vals[d] for d in DIMENSIONS),
            }
        deltas.append(record)
    data.write_rows(out / "blind.jsonl", packets)
    data.write_rows(out / "blind_key.jsonl", keys)
    data.write_rows(out / "official_paired.jsonl", deltas)
    report = {}
    for m in deltas[0]["base"]:
        left, right = ([r[a][m] for r in deltas] for a in ("base", "sft"))
        result = pair(left, right, [r["qid"] for r in deltas])
        report[m] = {
            **result,
            "ties": len(ids) - result["wins"] - result["losses"],
            "base": mean(left),
            "sft": mean(right),
        }
    data.write_json(out / "official_paired_summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data.verify(offline.SOURCE)
    args.output.mkdir(exist_ok=False, parents=True)
    statistical_controls(offline.SOURCE, args.output)
    reason_information(offline.SOURCE, args.output)
    archived_comparison(offline.SOURCE, args.output)
