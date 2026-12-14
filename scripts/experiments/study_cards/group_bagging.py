"""Check whether averaging over training-question groups stabilizes the frozen fallback."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.experiments.study_cards import matrix_router as mr

qp, tb = mr.qp, mr.tb


def ensemble(x, y, groups, indices):
    rng = np.random.default_rng(42)
    component_ids = np.unique(groups[indices])
    members = {k: indices[groups[indices] == k] for k in component_ids}
    models = []
    for _ in range(20):
        draws = rng.choice(component_ids, len(component_ids), replace=True)
        sample = np.concatenate([members[k] for k in draws])
        if len(np.unique(y[sample])) != 4:
            raise ValueError("Class absent in bootstrap")
        models.append(tb.model_fit(x, y, sample, 10, 1.0))
    return models


def run(out, router):
    out.mkdir(exist_ok=False, parents=True)
    src = tb.offline.SOURCE
    tb.data.verify(src)
    train, stage, dev = [
        tb.data.read_jsonl(src / f)
        for f in ("sft_memory_first.jsonl", "stage2.jsonl", tb.data.DEV_PROMPTS)
    ]
    if any(tb.data.overlaps(train, stage + dev).values()) or any(
        tb.data.overlaps(stage, dev).values()
    ):
        raise ValueError("Panel overlap")
    rows = train + stage + dev
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != 700 or (len(train), len(stage), len(dev)) != (420, 140, 140):
        raise ValueError("Wrong panel")
    y = np.asarray([tb.data.assistant_target(r)["diagnosis"] for r in train])
    x = np.asarray([qp.vector(r)[0][:11] for r in rows], dtype=object)
    values = np.asarray([mr.numeric(row) for row in x])
    oof = {r["id"]: r for r in tb.data.read_jsonl(mr.SOURCE / "oof.jsonl")}
    groups = np.asarray([oof[k]["group"] for k in ids[:420]])
    folds = np.asarray([oof[k]["fold"] for k in ids[:420]])
    spec = tb.data.read_json(router / "selection.json")
    rule = spec["arms"]["base"]["best"]
    if spec["primary"] != "base" or rule["depth"] <= 0:
        raise ValueError("Expected incumbent tree")
    tr = np.arange(420)

    def readout(models, tree, indices):
        classes = models[0].classes_
        assert all(np.array_equal(m.classes_, classes) for m in models)
        mean = np.mean([m.predict_proba(x[indices]) for m in models], axis=0)
        return mr.gated(
            tree,
            values[indices],
            classes[mean.argmax(axis=1)].astype(object),
            rule["confidence"],
            rule["mode"],
        ).tolist()

    trial = np.empty(420, dtype=object)
    for f in range(5):
        a, b = tr[folds != f], tr[folds == f]
        if np.intersect1d(groups[a], groups[b]).size:
            raise ValueError("Fold group leakage")
        tree = mr.fit_tree(values[a], y[a], rule["depth"], rule["leaf"])
        trial[b] = readout(ensemble(x, y, groups, a), tree, b)
    score = tb.offline.summary(y, trial.tolist())
    passes = (
        score["correct"] >= rule["hits"]
        and score["macro_f1"] >= rule["macro"]
        and score["classes"][qp.TRANSFER]["correct"] >= rule["transfer"]
    )
    report = {
        "oof": score,
        "control": rule,
        "seed": 42,
        "estimators": 20,
        "evaluate_stage": passes,
        "evaluate_dev": False,
    }
    tb.data.write_rows(
        out / "oof.jsonl",
        [{"id": k, "prediction": v} for k, v in zip(ids[:420], trial, strict=True)],
    )
    if passes:
        models = ensemble(x, y, groups, tr)
        tree = joblib.load(router / "base_tree.joblib")
        prior = tb.data.read_jsonl(router / "predictions_before_labels.jsonl")
        assert ids[420:] == [r["id"] for r in prior]

        def panel(name, indices):
            new = readout(models, tree, indices)
            old = [prior[i - 420]["base_selected"] for i in indices]
            tb.data.write_rows(
                out / (name + "_before_labels.jsonl"),
                [
                    {"id": ids[i], "prediction": p, "control": b}
                    for i, p, b in zip(indices, new, old, strict=True)
                ],
            )
            return new, old

        pred, old = panel("stage", np.arange(420, 560))
        gold = [tb.data.assistant_target(r)["diagnosis"] for r in stage]
        report["stage"] = tb.offline.summary(gold, pred)
        control = tb.offline.summary(gold, old)
        report["evaluate_dev"] = (
            report["stage"]["correct"] > control["correct"]
            and report["stage"]["macro_f1"] >= control["macro_f1"]
        )
        if report["evaluate_dev"]:
            joblib.dump(models, out / "fallback.joblib")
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("router", type=Path)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.out, args.router)
