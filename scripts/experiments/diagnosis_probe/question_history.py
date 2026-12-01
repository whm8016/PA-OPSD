"""Measure the contribution of current-question text to the frozen diagnosis baseline."""

import argparse
import re
from pathlib import Path

import numpy as np
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.experiments.diagnosis_probe import baseline_summary, offline
from scripts.experiments.gold_evidence_first import data


def stem(row):
    content = row["messages"][1]["content"]
    current = content.split("\n\n### CURRENT QUESTION\n")[1].split("\n\n### MEMORY QUERIES\n")[0]
    header, body = current.split("\n", 1)
    if not re.fullmatch(r"\[\d+\]", header):
        raise ValueError("Missing current-question ID")
    body = re.split(r"\n(?:知识点|时间|结果):", body, maxsplit=1)[0]
    return re.sub(r"question_\d+-image_\d+", "插图", body)


def predict(texts, stats, labels, train, test, *, joint_probabilities=False):
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
    train_text = tfidf.fit_transform(texts[train])
    test_text = tfidf.transform(texts[test])
    scale = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                          StandardScaler())
    train_stats = scale.fit_transform(stats[train])
    test_stats = scale.transform(stats[test])
    result = {}
    for name, x, xt in [
        ("text", train_text, test_text), ("history", train_stats, test_stats),
        ("both", hstack([train_stats, train_text]), hstack([test_stats, test_text])),
    ]:
        model = LogisticRegression(class_weight="balanced", C=1, max_iter=2000)
        model.fit(x, labels[train])
        result[name] = model.predict(xt).tolist()
        if name == "both" and joint_probabilities:
            result["probabilities"] = [
                dict(zip(model.classes_, scores.tolist(), strict=True)) for scores in model.predict_proba(xt)
            ]
    return result


def run(features, tree_run, source, out):
    fit_file, dev_file = features / "classifier_fit_features.jsonl", features / "classifier_dev.jsonl"
    folds_file = tree_run / "fold_predictions.jsonl"
    folds = data.read_jsonl(folds_file)
    source_files = [source / "sft_memory_first.jsonl", source / data.DEV_PROMPTS,
                    source / data.DEV_REFERENCES, source / "stage2.jsonl"]
    train_rows, dev_prompts, dev_refs, stage_rows = (data.read_jsonl(p) for p in source_files)
    prompts = {r["sample_id"]: r for r in [*train_rows, *dev_prompts, *stage_rows]}
    stats_rows = {r["sample_id"]: r for r in data.read_jsonl(fit_file)}
    dev = data.read_jsonl(dev_file)
    train_gold = {r["sample_id"]: data.assistant_target(r)["diagnosis"] for r in train_rows}
    dev_gold = {r["sample_id"]: r["target"]["diagnosis"] for r in dev_refs}
    if train_gold != {r["sample_id"]: r["gold"] for r in folds} or (
        dev_gold != {r["sample_id"]: r["gold"] for r in dev}
    ):
        raise ValueError("Fold or development labels differ from source")
    if any(train_gold[k] != stats_rows[k]["gold"] for k in train_gold):
        raise ValueError("Training features carry different labels")
    qids = {r["sample_id"]: data.group_metadata(r)["qid"] for r in dev_prompts}
    if qids != {r["sample_id"]: r["qid"] for r in dev}:
        raise ValueError("Development clustering differs from frozen prompts")
    if any(data.overlaps(train_rows, stage_rows).values()):
        raise ValueError("Stage2 check shares students, questions, stems or histories with training")
    stage = []
    for row in stage_rows:
        feature = stats_rows[row["sample_id"]]
        if feature["gold"] != data.assistant_target(row)["diagnosis"] or feature.get("split") != "stage2":
            raise ValueError("Stage2 features differ from frozen training-pool references")
        stage.append(dict(feature, qid=data.group_metadata(row)["qid"]))
    records = [stats_rows[r["sample_id"]] for r in folds] + dev + stage
    ids = [r["sample_id"] for r in records]
    if (len(folds), len(dev), len(stage), len(set(ids))) != (420, 140, 140, 700) or set(ids) != prompts.keys():
        raise ValueError("Unexpected training, development or stage2 sample IDs")
    names = list(records[0]["statistics"])
    texts = np.array([stem(prompts[key]) for key in ids])
    stats = np.array([[r["statistics"][k] for k in names] for r in records], dtype=float)
    labels = np.array([r["gold"] for r in records])
    f = np.array([r["fold"] for r in folds])
    oof = {name: [None] * len(f) for name in ("history", "text", "both")}
    for fold in range(5):
        held = np.flatnonzero(f == fold)
        for name, predictions in predict(texts, stats, labels, np.flatnonzero(f != fold), held).items():
            for i, pred in zip(held, predictions, strict=True):
                oof[name][i] = pred
    external = predict(texts, stats, labels, np.arange(len(f)), np.arange(len(f), len(ids)))
    frozen = {k: v[:len(dev)] for k, v in external.items()}
    stage_predictions = {k: v[len(dev):] for k, v in external.items()}
    if oof["history"] != [r["predictions"]["logistic"] for r in folds] or (
        frozen["history"] != [r["predictions"]["sft_420"] for r in dev]
    ):
        raise ValueError("History-only model differs from the archived predictions")
    gold = [r["gold"] for r in dev]
    stage_gold = [r["gold"] for r in stage]
    training_texts = set(texts[:len(f)])
    overlap_checks = {}
    for name, rows, predictions in [("dev", dev, frozen), ("stage2", stage, stage_predictions)]:
        seen = [stem(prompts[r["sample_id"]]) in training_texts for r in rows]
        keep = [i for i, duplicate in enumerate(seen) if not duplicate]
        overlap_checks[name] = {
            "matched_train": [r["sample_id"] for r, duplicate in zip(rows, seen, strict=True) if duplicate],
            "unmatched_scores": {k: offline.summary([rows[i]["gold"] for i in keep], [v[i] for i in keep])
                                 for k, v in predictions.items()},
        }
    report = {
        "sklearn": sklearn.__version__, "features": names, "char_ngrams": [1, 3],
        "min_df": 2, "sublinear_tf": True, "class_weight": "balanced", "C": 1,
        "cv": {k: offline.summary(labels[:len(f)], v) for k, v in oof.items()},
        "dev": {k: offline.summary(gold, v) for k, v in frozen.items()},
        "both_minus_history": baseline_summary.paired_delta(
            [r["qid"] for r in dev], gold, frozen["history"], frozen["both"]
        ),
        "stage2": {k: offline.summary(stage_gold, v) for k, v in stage_predictions.items()},
        "stage2_both_minus_history": baseline_summary.paired_delta(
            [r["qid"] for r in stage], stage_gold, stage_predictions["history"], stage_predictions["both"]
        ),
        "clean_text_overlap": overlap_checks,
        "inputs_sha256": {p.name: data.digest(p) for p in [fit_file, dev_file, folds_file, *source_files]},
    }
    out.mkdir(exist_ok=False, parents=True)
    data.write_json(out / "summary.json", report)
    for filename, rows, predictions in [
        ("fold_predictions.jsonl", folds, oof), ("dev_predictions.jsonl", dev, frozen),
        ("stage2_predictions.jsonl", stage, stage_predictions),
    ]:
        data.write_rows(out / filename, (
            {**{k: r[k] for k in ("sample_id", "gold", "fold", "qid") if k in r},
             "predictions": {k: v[i] for k, v in predictions.items()}} for i, r in enumerate(rows)
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("tree_run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=offline.SOURCE)
    args = parser.parse_args()
    run(args.features, args.tree_run, args.source, args.out)
