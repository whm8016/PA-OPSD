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


def summarize(bundle, run, mode):
    ids = evaluation.dev_inputs(bundle)["ids"]
    annotations = archive.prediction_rows(bundle / "gold.jsonl", ids)
    inputs = archive.prediction_rows(bundle / "inputs.jsonl", ids)
    gold = [annotations[k]["diagnosis"].strip() for k in ids]
    questions = [question_group(inputs[k]["question_info"])[0] for k in ids]
    raw_predictions = verified_predictions(bundle, run, ids, mode)
    predictions = [
        [label if label in archive.LABELS else None for label in arm]
        for arm in raw_predictions
    ]
    result = {"mode": mode, "scoring": "offline exact diagnosis, no judge", "cases": len(ids)}
    for arm, raw, labels in zip(("base", "trained"), raw_predictions, predictions, strict=True):
        report = offline.summary(gold, labels)
        for values in report["classes"].values():
            values["recall"] = values["correct"] / values["support"]
        report["observed_label_macro_f1"] = report["macro_f1"] * len(archive.LABELS) / len(set(gold) | set(raw))
        result[arm] = report
    result["paired_four_gold_labels"] = baseline_summary.paired_delta(questions, gold, *predictions)
    cases = [
        {"_key": key, "qid": qid, "gold": label, "base": base, "trained": trained}
        for key, qid, label, base, trained in zip(ids, questions, gold, *raw_predictions, strict=True)
    ]
    return result, cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Directory containing train, dev and fixed_prefix")
    parser.add_argument("--mode", choices=("free", "fixed"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report, cases = summarize(args.bundle, args.run, args.mode)
    args.out.mkdir(parents=True, exist_ok=False)
    archive.write_json(args.out / "summary.json", report)
    archive.write_rows(args.out / "paired.jsonl", cases)
