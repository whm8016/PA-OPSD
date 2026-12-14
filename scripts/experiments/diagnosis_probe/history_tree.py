"""Select a small history classifier on grouped training folds, then compare on dev."""

import argparse
from pathlib import Path

import numpy as np
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from scripts.build_pa_opsd_gold_split import components
from scripts.experiments.diagnosis_probe import baseline_summary, offline
from scripts.experiments.gold_evidence_first import data


def train_model(name, x, y):
    if name == "logistic":
        return offline.fit_logistic(x, y)
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        DecisionTreeClassifier(
            max_depth=int(name.removeprefix("depth_")), min_samples_leaf=8,
            class_weight="balanced", random_state=42,
        ),
    ).fit(x, y)


def run(features, source, out):
    fit_file = features / "classifier_fit_features.jsonl"
    dev_file = features / "classifier_dev.jsonl"
    train_file = source / "sft_memory_first.jsonl"
    train = data.read_jsonl(train_file)
    fit = {r["sample_id"]: r for r in data.read_jsonl(fit_file)}
    train_ids = [r["sample_id"] for r in train]
    labels = np.array([data.assistant_target(r)["diagnosis"] for r in train])
    if len(set(train_ids)) != 420 or len(train_ids) != 420 or any(
        fit[key]["gold"] != label for key, label in zip(train_ids, labels, strict=True)
    ):
        raise ValueError("Expected the ordinary SFT's 420 distinct labeled examples")
    names = list(fit[train_ids[0]]["statistics"])

    def matrix(rows):
        return np.array([[r["statistics"][key] for key in names] for r in rows], dtype=float)

    x = matrix(fit[key] for key in train_ids)
    metadata = [dict(data.group_metadata(row), index=i) for i, row in enumerate(train)]
    groups = np.empty(len(train), dtype=int)
    for group_id, group in enumerate(components(metadata)):
        for row in group:
            groups[row["index"]] = group_id
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(x, labels, groups))
    candidates = ["logistic", "depth_2", "depth_3", "depth_4", "depth_5"]
    oof = {name: [None] * len(train) for name in candidates}
    fold_ids = np.full(len(train), -1)
    for index, (training, held) in enumerate(folds):
        if set(groups[training]) & set(groups[held]) or (fold_ids[held] != -1).any():
            raise ValueError("Training fold overlap")
        fold_ids[held] = index
        for name in candidates:
            model = train_model(name, x[training], labels[training])
            for i, pred in zip(held, model.predict(x[held]), strict=True):
                oof[name][i] = pred
    if (fold_ids == -1).any():
        raise ValueError("Incomplete held-out coverage")
    cv = {name: offline.summary(labels, preds) for name, preds in oof.items()}
    winner = max(candidates, key=lambda name: cv[name]["macro_f1"])
    tree = max(candidates[1:], key=lambda name: cv[name]["macro_f1"])
    models = {name: train_model(name, x, labels) for name in ("logistic", tree)}

    dev = data.read_jsonl(dev_file)
    dev_prompts = data.read_jsonl(source / data.DEV_PROMPTS)
    dev_groups = {r["sample_id"]: data.group_metadata(r) for r in dev_prompts}
    if len(dev) != 140 or len(dev_groups) != 140 or {r["sample_id"] for r in dev} != dev_groups.keys():
        raise ValueError("Unexpected development sample IDs")
    for field in data.GROUP_FIELDS:
        if ({r[field] for r in metadata} & {r[field] for r in dev_groups.values()}) - {None}:
            raise ValueError(f"Train and dev share {field}")
    if any(r["qid"] != dev_groups[r["sample_id"]]["qid"] for r in dev):
        raise ValueError("Development question IDs differ")
    gold = [r["gold"] for r in dev]
    ref_file = source / data.DEV_REFERENCES
    references = {r["sample_id"]: r["target"]["diagnosis"] for r in data.read_jsonl(ref_file)}
    if references != {r["sample_id"]: r["gold"] for r in dev}:
        raise ValueError("Development labels differ from the frozen references")
    preds = {name: model.predict(matrix(dev)).tolist() for name, model in models.items()}
    if preds["logistic"] != [r["predictions"]["sft_420"] for r in dev]:
        raise ValueError("Archived logistic baseline did not reproduce")
    report = {
        "features": names, "sklearn": sklearn.__version__, "group_fields": data.GROUP_FIELDS,
        "train_groups": len(set(groups)), "fold_sizes": np.bincount(fold_ids).tolist(),
        "selection": "Pooled five-fold training OOF macro-F1; ties by candidate order",
        "seed": 42, "min_samples_leaf": 8, "winner": winner, "selected_tree": tree, "cv": cv,
        "dev": {name: offline.summary(gold, p) for name, p in preds.items()},
        "tree_minus_logistic": baseline_summary.paired_delta(
            [r["qid"] for r in dev], gold, preds["logistic"], preds[tree]
        ),
        "inputs_sha256": {p.name: data.digest(p) for p in (
            train_file, fit_file, dev_file, source / data.DEV_PROMPTS, ref_file
        )},
    }
    out.mkdir(exist_ok=False, parents=True)
    data.write_json(out / "summary.json", report)
    data.write_rows(out / "fold_predictions.jsonl", (
        {"sample_id": key, "group": int(groups[i]), "fold": int(fold_ids[i]),
         "gold": labels[i], "predictions": {k: v[i] for k, v in oof.items()}}
        for i, key in enumerate(train_ids)
    ))
    data.write_rows(out / "dev_predictions.jsonl", (
        {"sample_id": r["sample_id"], "qid": r["qid"], "gold": r["gold"],
         "predictions": {k: v[i] for k, v in preds.items()}} for i, r in enumerate(dev)
    ))
    imputer, classifier = models[tree].steps
    report_imputer = dict(zip(names, imputer[1].statistics_.tolist(), strict=True))
    data.write_json(out / "imputation_medians.json", report_imputer)
    rules = export_text(classifier[1], feature_names=list(imputer[1].get_feature_names_out(names)),
                        decimals=15)
    (out / "tree.txt").write_text(rules, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=offline.SOURCE)
    args = parser.parse_args()
    run(args.features, args.source, args.out)
