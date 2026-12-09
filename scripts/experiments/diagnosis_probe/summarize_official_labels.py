"""Compare the frozen development predictions locally without a judge."""

import argparse
import math
from pathlib import Path

from scripts.build_pa_opsd_gold_split import question_group
from scripts.experiments.diagnosis_probe import baseline_summary, offline
from scripts.experiments.diagnosis_probe import eval_official_labels as evaluation

archive = evaluation.archive


def verified_predictions(bundle, run, ids, mode):
    training = run / "train/receipt.json"
    adapter = run / "train/adapter/adapter_model.safetensors"
    base = bundle / "base.jsonl"
    if mode == "free":
        dev = run / "dev"
        receipt = archive.read_json(dev / "generation.json")
        if receipt["model"] != evaluation.ARM or receipt["samples"] != len(ids):
            raise ValueError("Unexpected free generation protocol")
        path = evaluation.data.checked(
            dev / evaluation.ARM / "official_140.jsonl", receipt["prediction"]
        )
        first, second = [archive.prediction_rows(p, ids) for p in (base, path)]
        if any(archive.inference_failure(r) for r in (*first.values(), *second.values())):
            raise ValueError("Unresolved generation service failure")
        labels = [[rows[key]["diagnosis"].strip() for key in ids] for rows in (first, second)]
        training_key, base_key = "training", "base_predictions"
    else:
        folder = run / "fixed_prefix"
        receipt = archive.read_json(folder / "settings.json")
        rows = archive.prediction_rows(folder / "fixed_prefix.jsonl", ids)
        for row in rows.values():
            for arm in ("base", "trained"):
                scores = row[arm + "_scores"]
                if (set(scores) != set(archive.LABELS)
                        or not all(math.isfinite(v) for v in scores.values())
                        or row[arm] != max(scores, key=scores.get)):
                    raise ValueError(f"Unexpected candidate scores for {row['_key']}")
        labels = [[rows[key][arm] for key in ids] for arm in ("base", "trained")]
        training_key, base_key = "training_receipt", "prefix_source"

    if receipt["bundle"] != evaluation.BUNDLE:
        raise ValueError("Unexpected LongTutor development bundle")
    evaluation.data.checked(base, receipt[base_key])
    evaluation.data.checked(training, receipt[training_key])
    evaluation.data.checked(adapter, receipt["adapter"])
    return labels


ORIGINAL_RECEIPT = "2e693e0b4e512ae6e644e093cca1d23f0be5ef575aa4bd3f93526721fe3f21e7"


ORIGINAL_PREDICTION = "a353a96cbdfbb69e17a71e1b03502e3f783e10d64675f7ee2851f8ccd3ba7ee3"


def check_weighted_comparison(config, original_prediction):
    counts = {"Procedural Error": 213, "Recall Failure": 88, "Conceptual Gap": 76, "Transfer Deficit": 43}
    expected = {label: 105 / count for label, count in counts.items()}
    if original_prediction != ORIGINAL_PREDICTION:
        raise ValueError("Expected the archived unweighted student predictions")
    if config.get("class_counts_full_train") != counts or config.get("class_weights") != expected:
        raise ValueError("Unexpected per-class counts or weights")


def summarize(bundle, run, mode, unweighted_run=None):
    ids = evaluation.dev_inputs(bundle)["ids"]
    annotations = archive.prediction_rows(bundle / "gold.jsonl", ids)
    inputs = archive.prediction_rows(bundle / "inputs.jsonl", ids)
    gold = [annotations[k]["diagnosis"].strip() for k in ids]
    questions = [question_group(inputs[k]["question_info"])[0] for k in ids]
    raw_predictions = verified_predictions(bundle, run, ids, mode)
    arms = ("base", "trained")
    comparison = {}
    if unweighted_run is not None:
        if mode != "free":
            raise ValueError("The weighted development comparison uses official free generation")
        previous = evaluation.data.checked(unweighted_run / "train/receipt.json", ORIGINAL_RECEIPT)
        current = run / "train/receipt.json"
        before, after = [archive.read_json(p)["config"] for p in (previous, current)]
        if after.get("class_weighting") != "balanced" or any(
            after.get(k) != v for k, v in before.items() if k != "training_code"
        ):
            raise ValueError("Unexpected training configuration for the weighted comparison")
        old_gen, new_gen = [archive.read_json(root / "dev/generation.json")
                            for root in (unweighted_run, run)]
        check_weighted_comparison(after, old_gen["prediction"])
        if (old_gen["adapter"] == new_gen["adapter"] or any(
            old_gen[k] != new_gen[k] for k in ("inference", "vllm", "upstream", "bundle")
        )):
            raise ValueError("Expected distinct adapters and matching generation protocols")
        orders = []
        for root in (unweighted_run, run):
            receipt = archive.read_json(root / "train/receipt.json")
            path = evaluation.data.checked(root / "train/steps.jsonl", receipt["files"]["steps.jsonl"])
            orders.append([step["ids"] for step in archive.rows(path)])
        if orders[0] != orders[1]:
            raise ValueError("Training example order or optimizer batches changed")
        old = verified_predictions(bundle, unweighted_run, ids, mode)
        raw_predictions = [old[1], raw_predictions[1]]
        arms = ("unweighted", "weighted")
        comparison = {arm: archive.digest(path) for arm, path in zip(arms, (previous, current), strict=True)}
    predictions = [
        [label if label in archive.LABELS else None for label in arm]
        for arm in raw_predictions
    ]
    result = {"mode": mode, "scoring": "offline exact diagnosis, no judge", "cases": len(ids)}
    if comparison:
        result["training_receipts"] = comparison
        result["prediction_hashes"] = {"unweighted": old_gen["prediction"], "weighted": new_gen["prediction"]}
    for arm, raw, labels in zip(arms, raw_predictions, predictions, strict=True):
        report = offline.summary(gold, labels)
        for values in report["classes"].values():
            values["recall"] = values["correct"] / values["support"]
        report["observed_label_macro_f1"] = report["macro_f1"] * len(archive.LABELS) / len(set(gold) | set(raw))
        result[arm] = report
    result["paired_four_gold_labels"] = baseline_summary.paired_delta(questions, gold, *predictions)
    cases = [
        {"_key": key, "qid": qid, "gold": label, arms[0]: base, arms[1]: trained}
        for key, qid, label, base, trained in zip(ids, questions, gold, *raw_predictions, strict=True)
    ]
    return result, cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Directory containing train, dev and fixed_prefix")
    parser.add_argument("--mode", choices=("free", "fixed"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--unweighted-run", type=Path, help="Compare weighted and archived unweighted students")
    args = parser.parse_args()
    report, cases = summarize(args.bundle, args.run, args.mode, args.unweighted_run)
    args.out.mkdir(parents=True, exist_ok=False)
    archive.write_json(args.out / "summary.json", report)
    archive.write_rows(args.out / "paired.jsonl", cases)
