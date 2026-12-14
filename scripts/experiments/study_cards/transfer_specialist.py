"""Evaluate a binary readout only where the frozen history router predicts step or transfer."""

import argparse
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from scripts.experiments.study_cards import matrix_router as mr

qp, tb = mr.qp, mr.tb
STEP, TRANSFER = "Procedural Error", qp.TRANSFER
PAIR = (STEP, TRANSFER)


def texts(row, historical):
    cur, history = tb.cc.unpack(row)
    meta, tags, asks, _, _ = qp.item(cur)
    parts = [tb.question_history.stem(row), *sorted(tags), *sorted(asks)]
    if historical:
        evidence = qp.pair_features(cur, history)[-1]
        if evidence:
            first = evidence[0]
            past = history[first["position"] - 1]
            if tb.fields(past)["date"] > meta["date"]:
                raise ValueError("Future evidence")
            past_stem = re.split(
                r"\n(?:知识点|时间|结果):", past.split("\n", 1)[1], maxsplit=1
            )[0]
            parts += [
                re.sub(r"question_\d+-image_\d+", "插图", past_stem),
                *["新增要求" + a for a in first["added"]],
                *["先前要求" + a for a in first["removed"]],
            ]
    return "\n".join(parts)


def fit(text, truth, qids, ix, equal_questions, c):
    take = ix[np.isin(truth[ix], PAIR)]
    counts = Counter(qids[take])
    weights = (
        np.asarray([1 / counts[q] for q in qids[take]])
        if equal_questions
        else np.ones(len(take))
    )
    weights /= np.mean(weights)
    model = make_pipeline(
        TfidfVectorizer(
            analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True
        ),
        LogisticRegression(
            C=c, max_iter=1000, class_weight="balanced", random_state=42
        ),
    )
    return model.fit(text[take], truth[take], logisticregression__sample_weight=weights)


def predict(fallback, margin, cutoff):
    answer = fallback.copy()
    mask = np.isin(answer, PAIR)
    answer[mask] = np.where(margin[mask] > cutoff, TRANSFER, STEP)
    return answer


def run(out, router_dir):
    out.mkdir(exist_ok=False, parents=True)
    src = tb.offline.SOURCE
    tb.data.verify(src)
    train = tb.data.read_jsonl(src / "sft_memory_first.jsonl")
    stage = tb.data.read_jsonl(src / "stage2.jsonl")
    dev = tb.data.read_jsonl(src / tb.data.DEV_PROMPTS)
    for a, b in ((train, stage), (train, dev), (stage, dev)):
        if any(tb.data.overlaps(a, b).values()):
            raise ValueError("Overlapping panels")
    rows = train + stage + dev
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != 700 or (len(train), len(stage), len(dev)) != (420, 140, 140):
        raise ValueError("Wrong panel")
    truth = np.asarray([tb.data.assistant_target(r)["diagnosis"] for r in train])
    qids = np.asarray([tb.data.group_metadata(r)["qid"] for r in rows])
    oof = {r["id"]: r for r in tb.data.read_jsonl(mr.SOURCE / "oof.jsonl")}
    fold = np.asarray([oof[k]["fold"] for k in ids[:420]])
    folds = [(np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in range(5)]
    prev = tb.data.read_json(router_dir / "selection.json")
    arm = prev["primary"]
    selected = prev["arms"][arm]["best"]
    col = (
        0
        if arm == "base"
        else tb.data.read_json(mr.SOURCE / "selection.json")["chosen"]
    )
    fallback = np.asarray([oof[k]["predictions"][col] for k in ids[:420]], dtype=object)
    values = np.asarray([mr.numeric(qp.vector(r)[0]) for r in train])
    for a, b in folds:
        if selected["mode"] != "original":
            tree = (
                mr.fit_tree(values[a], truth[a], selected["depth"], selected["leaf"])
                if selected["depth"]
                else None
            )
            fallback[b] = mr.gated(
                tree, values[b], fallback[b], selected["confidence"], selected["mode"]
            )
    base = tb.offline.summary(truth, fallback.tolist())
    grid = []
    best_key = (base["correct"], base["macro_f1"])
    config = None
    panels = {h: np.asarray([texts(r, h) for r in rows]) for h in (False, True)}
    for h, text in panels.items():
        for eq in (False, True):
            for c in (0.5, 2.0):
                margins = np.zeros(420)
                for a, b in folds:
                    model = fit(text, truth, qids, a, eq, c)
                    assert tuple(model.classes_) == PAIR
                    margins[b] = model.decision_function(text[b])
                for cutoff in (-0.25, 0, 0.25, 0.5, 0.75, 1):
                    pred = predict(fallback, margins, cutoff)
                    s = tb.offline.summary(truth, pred.tolist())
                    params = {
                        "historical": h,
                        "equal_questions": eq,
                        "c": c,
                        "cutoff": cutoff,
                    }
                    hits = s["classes"][TRANSFER]["correct"]
                    grid.append(
                        dict(
                            **params,
                            hits=s["correct"],
                            macro=s["macro_f1"],
                            transfer=hits,
                        )
                    )
                    rank = (s["correct"], s["macro_f1"])
                    if (
                        hits >= base["classes"][TRANSFER]["correct"]
                        and s["macro_f1"] >= base["macro_f1"]
                        and rank > best_key
                    ):
                        config, best_key = params, rank
    tb.data.write_json(
        out / "selection.json",
        {"best": config, "best_oof": best_key, "baseline": base, "grid": grid},
    )
    prior = tb.data.read_jsonl(router_dir / "predictions_before_labels.jsonl")
    assert ids[420:] == [r["id"] for r in prior]
    before = np.asarray([r[arm + "_selected"] for r in prior], dtype=object)
    after = before.copy()
    if config is not None:
        text = panels[config["historical"]]
        model = fit(
            text, truth, qids, np.arange(420), config["equal_questions"], config["c"]
        )
        after = predict(before, model.decision_function(text[420:]), config["cutoff"])
        joblib.dump(model, out / "specialist.joblib")
    tb.data.write_rows(
        out / "predictions_before_labels.jsonl",
        [
            {"id": k, "baseline": b, "prediction": p}
            for k, b, p in zip(ids[420:], before, after, strict=True)
        ],
    )
    refs = {
        r["sample_id"]: r["target"]["diagnosis"]
        for r in tb.data.read_jsonl(src / tb.data.DEV_REFERENCES)
    }
    gold = [tb.data.assistant_target(r)["diagnosis"] for r in stage] + [
        refs[k] for k in ids[560:]
    ]
    report = {}
    for name, sl in (("stage", slice(0, 140)), ("dev", slice(140, None))):
        report[name] = {
            "control": tb.offline.summary(gold[sl], before[sl].tolist()),
            "new": tb.offline.summary(gold[sl], after[sl].tolist()),
            "paired": tb.baseline_summary.paired_delta(
                qids[420:][sl], gold[sl], before[sl], after[sl]
            ),
        }
    tb.data.write_json(out / "summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("router_dir", type=Path)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.out, args.router_dir)
