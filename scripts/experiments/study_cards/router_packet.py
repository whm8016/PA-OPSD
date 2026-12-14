"""Build paired Content OPD inputs from the frozen official-prefix router."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import matrix_router as router
from .content_opsd import messages

tb = router.tb
data = tb.data
ROUTER = Path("outputs/pa_opsd/matrix_router_20261211_r1")
STEPS = Path("data/pa_opsd/content_teacher_steps.tsv")
EXAMPLES = Path("data/pa_opsd/content_reference_excerpts.tsv")


def table(path):
    result = {}
    for line in path.read_text(encoding="utf8").splitlines():
        keys, note = line.split("\t")
        for key in keys.split():
            if key in result or not note.strip():
                raise ValueError(f"Invalid teaching note {key}")
            result[key] = note
    return result


def decide(config, tree, values, basic):
    if config["mode"] == "original":
        return basic
    return router.gated(tree, values, basic, config["confidence"], config["mode"])


def fold_predictions(X, values, y, groups, outer):
    pred = np.empty(len(y), dtype=object)
    logs = []
    for fold, (fit, held) in enumerate(outer):
        local = np.arange(len(fit))
        inner = tb.grouped(groups[fit], y[fit], local, 3)
        fallback = np.empty(len(fit), dtype=object)
        for a, b in inner:
            m = router.qp.fit(X, y, fit[a], 0, 0)
            fallback[b] = m.predict(X[fit[b]])
        best, _ = router.select(values[fit], y[fit], inner, fallback)
        m = router.qp.fit(X, y, fit, 0, 0)
        tree = (
            router.fit_tree(values[fit], y[fit], best["depth"], best["leaf"])
            if best["depth"]
            else None
        )
        pred[held] = decide(best, tree, values[held], m.predict(X[held]).astype(object))
        logs.append(
            {"fold": fold, "fit": fit.tolist(), "held": held.tolist(), "config": best}
        )
    return pred.tolist(), logs


def prepare(out):
    src = tb.offline.SOURCE
    data.verify(src)
    source_hashes = data.read_json(ROUTER / "hashes.json")
    for path in (
        router.SOURCE / "base.joblib",
        ROUTER / "base_tree.joblib",
        ROUTER / "selection.json",
        ROUTER / "predictions_before_labels.jsonl",
    ):
        if data.digest(path) != source_hashes[path.as_posix()]:
            raise ValueError(f"Router artifact changed: {path}")
    tr, stage, dev = [
        data.read_jsonl(src / p)
        for p in ("sft_memory_first.jsonl", "stage2.jsonl", data.DEV_PROMPTS)
    ]
    for left, right in ((tr, stage), (tr, dev), (stage, dev)):
        if any(data.overlaps(left, right).values()):
            raise ValueError("Overlapping panels")
    rows = tr + stage + dev
    ids = [r["sample_id"] for r in rows]
    if (len(tr), len(stage), len(dev), len(set(ids))) != (420, 140, 140, 700):
        raise ValueError("Unexpected split")
    steps, excerpts = table(STEPS), table(EXAMPLES)
    X = np.array([router.qp.vector(r)[0] for r in rows], dtype=object)
    values = np.array([router.numeric(x) for x in X])
    y = np.array([data.assistant_target(r)["diagnosis"] for r in tr])
    groups = np.empty(len(tr), dtype=int)
    for group, part in enumerate(
        tb.components([dict(data.group_metadata(r), index=i) for i, r in enumerate(tr)])
    ):
        for r in part:
            groups[r["index"]] = group
    preds, folds = fold_predictions(
        X, values, y, groups, tb.grouped(groups, y, np.arange(len(tr)), 5)
    )
    config = data.read_json(ROUTER / "selection.json")
    if config["primary"] != "base":
        raise ValueError("Unexpected primary router")
    basic = joblib.load(router.SOURCE / "base.joblib").predict(X[420:]).astype(object)
    best = config["arms"]["base"]["best"]
    frozen = decide(best, joblib.load(ROUTER / "base_tree.joblib"), values[420:], basic)
    archive = data.read_jsonl(ROUTER / "predictions_before_labels.jsonl")
    if list(zip(ids[420:], frozen)) != [(r["id"], r["base_selected"]) for r in archive]:
        raise ValueError("Frozen router mismatch")
    preds.extend(frozen)
    # Only excerpts individually read against the math and free of claims about a learner.
    examples = {}
    for row in tr + stage:
        q = data.group_metadata(row)["qid"]
        ref = data.assistant_target(row)
        if q in excerpts and excerpts[q] in ref["content"]:
            examples[q, ref["diagnosis"]] = excerpts[q]
    records = []
    for i, (row, pred) in enumerate(zip(rows, preds, strict=True)):
        current, hist = tb.cc.unpack(row)
        _, card, _ = tb.cc.features(current, hist, (np.zeros(0), np.zeros(0)))
        record = {
            "id": ids[i],
            "prediction": pred,
            "public": messages(current, {"prediction": pred, "card": card}),
        }
        if i < 560:
            q = data.group_metadata(row)["qid"]
            record["private"] = steps[q]
            record["example"] = examples.get((q, pred), "")
        records.append(record)
    out.mkdir(parents=True, exist_ok=False)
    data.write_rows(out / "train.jsonl", records[:560])
    data.write_rows(out / "dev.jsonl", records[560:])
    data.write_json(out / "folds.json", {"ids": ids[:420], "folds": folds})
    data.write_json(
        out / "manifest.json",
        {
            "hashes": {s: data.digest(out / (s + ".jsonl")) for s in ("train", "dev")},
            "folds": data.digest(out / "folds.json"),
            "router": source_hashes,
            "steps": data.digest(STEPS),
            "excerpts": data.digest(EXAMPLES),
            "reference_rows": sum(bool(r["example"]) for r in records[:560]),
            "frozen_predictions_reproduced": len(frozen),
            "schema": "router-content-v1",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    with threadpool_limits(limits=1):
        prepare(parser.parse_args().out)
