"""Build training-only classifier targets for the PA diagnosis ablation."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.experiments.diagnosis_probe import offline, question_history
from scripts.experiments.diagnosis_probe.run import LABELS
from scripts.experiments.gold_evidence_first import data


def prepare(bundle, out):
    source = offline.SOURCE
    project = source.parents[1]
    cache = project / "diagnosis_student_420/run1/inputs"
    features = project / "strong_baseline_20261129/local/classifier_fit_features.jsonl"
    archive = json.loads((cache / "manifest.json").read_text())
    for path in [source / "sft_memory_first.jsonl", features]:
        if data.digest(path) != archive["inputs"][path.name]:
            raise ValueError(f"Changed classifier input: {path}")
    if (
        data.digest(cache / "train.jsonl") != archive["files"]["train.jsonl"]
        or list(LABELS) != archive["labels"]
    ):
        raise ValueError("Changed cached soft targets or label order")
    cached = {r["sample_id"]: r for r in data.read_jsonl(cache / "train.jsonl")}
    protocol = json.loads((bundle / "protocol.json").read_text())
    ids = protocol["train_ids"]
    fit = data.read_jsonl(source / "sft_memory_first.jsonl")
    source_manifest = json.loads((source / "manifest.json").read_text())
    if data.digest(source / "stage2.jsonl") != source_manifest["files"]["stage2.jsonl"]:
        raise ValueError("Changed held-out classifier input")
    stage = data.read_jsonl(source / "stage2.jsonl")
    fit_ids = [r["sample_id"] for r in fit]
    missing = set(ids) - cached.keys()
    extra = [r for r in stage if r["sample_id"] in missing]
    if len(extra) != len(missing) or {r["sample_id"] for r in extra} != missing:
        raise ValueError("Held-out classifier targets do not match the missing training IDs")
    if (
        len(fit_ids) != 420
        or set(fit_ids) != cached.keys()
        or any(data.overlaps(fit, extra).values())
    ):
        raise ValueError(
            "Classifier fit split is invalid or overlaps the held-out group"
        )
    stats = {r["sample_id"]: r["statistics"] for r in data.read_jsonl(features)}
    records = fit + extra
    names = list(stats[fit_ids[0]])
    features_matrix = np.array(
        [[stats[r["sample_id"]][k] for k in names] for r in records], dtype=float
    )
    texts = np.array([question_history.stem(r) for r in records])
    gold = np.array([data.assistant_target(r)["diagnosis"] for r in fit])
    # predict() indexes labels only on the fit rows.
    probs = (
        question_history.predict(
            texts,
            features_matrix,
            gold,
            np.arange(len(fit)),
            np.arange(len(fit), len(records)),
            joint_probabilities=True,
        )["probabilities"]
        if extra
        else []
    )
    held = {r["sample_id"]: p for r, p in zip(extra, probs, strict=True)}
    rows = []
    for key in ids:
        if key in cached:
            p = dict(zip(LABELS, cached[key]["teacher"], strict=True))
            origin = f"fold_{cached[key]['fold']}"
        else:
            p = held[key]
            origin = "held_out_from_420"
        rows.append({"id": key, "probabilities": p, "source": origin})
    out.mkdir(parents=True, exist_ok=False)
    data.write_rows(out / "soft_targets.jsonl", rows)
    protocol["sha256"]["soft_targets"] = data.digest(out / "soft_targets.jsonl")
    data.write_json(out / "protocol.json", protocol)
    data.write_json(
        out / "teacher_manifest.json",
        {
            "fit_ids": fit_ids,
            "held_out_ids": list(held),
            "overlap": data.overlaps(fit, extra),
            "archived_oof": data.digest(cache / "train.jsonl"),
            "stage2_sha256": data.digest(source / "stage2.jsonl"),
            "classifier_sha256": data.digest(Path(question_history.__file__)),
            "features_sha256": data.digest(features),
            "labels": list(LABELS),
            "soft_targets": protocol["sha256"]["soft_targets"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.bundle, args.out)
