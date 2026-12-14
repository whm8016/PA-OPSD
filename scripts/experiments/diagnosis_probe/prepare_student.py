"""Build identical diagnosis prompts and grouped out-of-fold teacher targets."""
import argparse
from pathlib import Path

import numpy as np

from scripts.experiments.diagnosis_probe import offline, question_history
from scripts.experiments.diagnosis_probe.run import LABELS
from scripts.experiments.gold_evidence_first import data

SYSTEM = (
    "根据学生的历史作答和当前题，选出当前错误最符合的一个诊断。"
    "A 遗忘（Recall Failure），B 概念缺口（Conceptual Gap），"
    "C 步骤错误（Procedural Error），D 迁移困难（Transfer Deficit）。只回答一个字母。"
)


def messages(row):
    user, marker, _ = row["messages"][1]["content"].partition("\n\n### MEMORY QUERIES\n")
    if not marker or "### CURRENT QUESTION\n" not in user:
        raise ValueError("Unexpected prompt")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def prepare(out):
    project = offline.SOURCE.parents[1]
    folds_path = project / "history_question_baselines/text/fold_predictions.jsonl"
    features_path = project / "strong_baseline_20261129/local/classifier_fit_features.jsonl"
    train_path = offline.SOURCE / "sft_memory_first.jsonl"
    dev_path = offline.SOURCE / data.DEV_PROMPTS
    refs_path = offline.SOURCE / data.DEV_REFERENCES
    folds = data.read_jsonl(folds_path)
    source = {r["sample_id"]: r for r in data.read_jsonl(train_path)}
    features = {r["sample_id"]: r for r in data.read_jsonl(features_path)}
    ids = [r["sample_id"] for r in folds]
    if len(ids) != 420 or set(ids) != source.keys() or len(source) != 420:
        raise ValueError("Unexpected training IDs")
    names = list(features[ids[0]]["statistics"])
    stats = np.array([[features[k]["statistics"][n] for n in names] for k in ids], dtype=float)
    texts = np.array([question_history.stem(source[k]) for k in ids])
    gold = np.array([data.assistant_target(source[k])["diagnosis"] for k in ids])
    fold = np.array([r["fold"] for r in folds])
    targets = {}
    for f in range(5):
        fit, held = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        if any(data.overlaps([source[ids[i]] for i in fit], [source[ids[i]] for i in held]).values()):
            raise ValueError("Overlapping train and teacher-target groups")
        output = question_history.predict(texts, stats, gold, fit, held, joint_probabilities=True)
        for i, prob in zip(held, output["probabilities"], strict=True):
            if (max(prob, key=prob.get) != folds[i]["predictions"]["both"] or gold[i] != folds[i]["gold"]
                    or not np.isclose(sum(prob.values()), 1) or set(prob) != set(LABELS)):
                raise ValueError("Teacher prediction or labels differ from archived baseline")
            targets[ids[i]] = [prob[label] for label in LABELS]
    train = [{"sample_id": k, "messages": messages(source[k]), "gold": gold[i],
              "fold": int(fold[i]), "teacher": targets[k]} for i, k in enumerate(ids)]
    dev = [{"sample_id": r["sample_id"], "messages": messages(r)} for r in data.read_jsonl(dev_path)]
    refs = {r["sample_id"]: r["target"]["diagnosis"] for r in data.read_jsonl(refs_path)}
    if {r["sample_id"] for r in dev} != refs.keys() or len(dev) != len(refs) or len(dev) != 140:
        raise ValueError("Unexpected development cohort")
    out.mkdir(parents=True, exist_ok=False)
    data.write_rows(out / "train.jsonl", train)
    data.write_rows(out / "dev.jsonl", dev)
    data.write_json(out / "manifest.json", {
        "labels": LABELS, "seed": 42, "inputs": {p.name: data.digest(p) for p in
            (train_path, folds_path, features_path, dev_path, refs_path)},
        "files": {n: data.digest(out / n) for n in ("train.jsonl", "dev.jsonl")},
        "teacher_oof": offline.summary(gold, [LABELS[int(np.argmax(r["teacher"]))] for r in train]),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out)
