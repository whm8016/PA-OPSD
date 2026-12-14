"""Select a strict-history diagnosis classifier, then export public conditioning cards."""

import argparse
import csv
import json
import math
import re
from datetime import timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.build_pa_opsd_gold_split import components
from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.diagnosis_probe import offline, question_history
from scripts.experiments.gold_evidence_first import data
from scripts.experiments.study_cards.trajectory import SPLIT, make_card

SILVER = Path("outputs/pa_opsd/archive_pre_gold_20261120/silver_baseline_20261120")
SCREEN = Path("outputs/pa_opsd/silver_quality_review_20261124/review_queue.jsonl")
XES = Path("data/xes3g5m/official/XES3G5M/question_level")
FILES = [XES / "train_valid_sequences_quelevel.csv", XES / "test_quelevel.csv"]
LABELS = offline.run.LABELS


def unpack(row):
    history, tail = (
        row["messages"][1]["content"]
        .removeprefix("### INTERACTION HISTORY\n")
        .split("\n\n### CURRENT QUESTION\n")
    )
    current = tail.split("\n\n### MEMORY QUERIES\n")[0]
    records = re.split(r"\n\n(?=\[\d+\]\n)", history) if history.strip() else []
    return current, records


def item_snapshots(cutoffs, excluded):
    """Online one-parameter IRT. Freeze a snapshot before each calendar month."""
    chunks = []
    for path in FILES:
        with path.open(encoding="utf8", newline="") as source:
            for row in csv.DictReader(source):
                if row["uid"] in excluded:
                    continue

                def ints(value):
                    return np.fromstring(value, sep=",", dtype=np.int64)

                q, y, t = (
                    ints(row[k]) for k in ("questions", "responses", "timestamps")
                )
                keep = (q >= 0) & np.isin(y, [0, 1]) & (t > 0) & (t < max(cutoffs))
                if "selectmasks" in row:
                    keep &= ints(row["selectmasks"]) == 1
                if keep.any():
                    chunks.append(
                        np.column_stack(
                            (
                                t[keep],
                                q[keep],
                                y[keep],
                                np.full(keep.sum(), int(row["uid"])),
                            )
                        )
                    )
    events = np.concatenate(chunks)
    events = events[np.argsort(events[:, 0], kind="stable")]
    ability = np.zeros(events[:, 3].max() + 1)
    difficulty = np.zeros(events[:, 1].max() + 1)
    count = np.zeros_like(difficulty, dtype=int)
    snapshots, start = {}, 0
    for cutoff in sorted(cutoffs):
        end = events[:, 0].searchsorted(cutoff)
        for _, q, y, u in events[start:end].tolist():
            p = 1 / (1 + math.exp(difficulty[q] - ability[u]))
            delta = 0.05 * (y - p)
            ability[u] += delta - 0.00005 * ability[u]
            difficulty[q] -= delta + 0.00005 * difficulty[q]
            count[q] += 1
        snapshots[cutoff] = difficulty.copy(), count.copy()
        start = end
    return snapshots, {
        "students": len(np.unique(events[:, 3])),
        "responses": len(events),
        "excluded_uids": len(excluded),
    }


def month(current):
    date = fields(current)["date"].replace(
        day=1, hour=0, minute=0, second=0, microsecond=0, tzinfo=timezone.utc
    )
    return int(date.timestamp() * 1000)


def kind(text):
    body = text.split("\n", 1)[1].split("\n知识点:")[0]
    return (
        body.split(":", 1)[0][:5],
        bool(re.search("至少|至多|几种|多少种|方案|实际|情境", body)),
        bool(re.search("先.*再|然后|分别|依次|第一步|第二步", body)),
    )


def features(current, history, snapshot):
    card = make_card(current, history)
    cur = fields(current)
    target = kind(current)
    difficulty, counts = snapshot
    q = int(cur["qid"])
    level = difficulty[q] if q < len(counts) and counts[q] else np.nan
    related = []
    for line in history:
        past = fields(line)
        if (
            past["date"] < cur["date"]
            and past["result"] in ("正确", "错误")
            and set(past["concepts"]) & set(cur["concepts"])
        ):
            related.append((kind(line), past["result"] == "正确", int(past["qid"])))
    base = list(card["base"].values()) + list(card["extra"].values())
    outcomes = [y for _, y, _ in related]
    acc = np.mean(outcomes) if outcomes else 0
    gap = card["base"]["距最近一次同知识点作答天数"]
    more = [
        not outcomes,
        acc < 0.5,
        bool(gap is not None and gap > 4 and acc > 0.8),
        bool(gap is not None and gap < 4 and acc > 0.5),
        *target[1:],
        target[0] == "填空",
        target[0] == "单选",
    ]
    for mask in (
        lambda k: k == target,
        lambda k: k != target,
        lambda k: k[1],
        lambda k: not any(k[1:]),
    ):
        yy = [y for k, y, _ in related if mask(k)]
        more.extend((len(yy), (1 + sum(yy)) / (2 + len(yy))))
    other = [
        difficulty[i] for _, y, i in related if y and i < len(counts) and counts[i]
    ]
    irt = [
        level,
        math.log1p(counts[q]) if q < len(counts) else 0,
        level - np.mean(other) if other else np.nan,
    ]
    evidence = list(dict.fromkeys(h["pos"] for h in card["evidence"].values()))
    brief = {
        "相关作答数": len(outcomes),
        "正确数": sum(outcomes),
        "距最近相关作答天数": gap,
        "同题型相关历史": [
            sum(y for k, y, _ in related if k == target),
            sum(k == target for k, _, _ in related),
        ],
        "可引用历史": [history[i - 1] for i in evidence],
    }
    return base + more + irt, brief, len(base)


def predict_public(directory, row):
    """Predict from an official-format public message, including previously unseen items."""
    report = json.loads((directory / "report.json").read_text(encoding="utf8"))
    for name in ("classifier.joblib", "irt.joblib"):
        if data.digest(directory / name) != report["hashes"][name]:
            raise ValueError("Classifier artifact mismatch")
    snapshots = joblib.load(directory / "irt.joblib")
    current, history = unpack(row)
    prior = [k for k in snapshots if k <= month(current)]
    snapshot = snapshots[max(prior)] if prior else (np.zeros(0), np.zeros(0, dtype=int))
    stats, card, _ = features(current, history, snapshot)
    model = joblib.load(directory / "classifier.joblib")
    x = np.array(
        [[question_history.stem(row), *[np.nan if v is None else v for v in stats]]],
        dtype=object,
    )
    return {"prediction": model.predict(x)[0], "card": card}


def estimator(config, width, base_width):
    family, feature_set, _, param = config
    stop = {"base": base_width, "type": width - 3, "irt": width}[feature_set]
    numeric = list(range(1, stop + 1))
    scale = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
    )
    if family == "tree":
        return make_pipeline(
            ColumnTransformer([("stats", scale, numeric)]),
            HistGradientBoostingClassifier(
                max_depth=param,
                max_iter=85,
                min_samples_leaf=12,
                l2_regularization=2,
                random_state=42,
            ),
        )
    text = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True
    )
    return make_pipeline(
        ColumnTransformer([("stats", scale, numeric), ("stem", text, 0)]),
        LogisticRegression(C=param, max_iter=1500),
    )


def fit(config, X, y, train, weak, base_width):
    weak_weight = config[2]
    indices = np.r_[train, weak] if weak_weight else train
    weights = (
        np.r_[np.ones(len(train)), np.full(len(weak), weak_weight)]
        if weak_weight
        else np.ones(len(train))
    )
    for label in LABELS:
        match = y[indices] == label
        weights[match] *= len(train) / (4 * weights[match].sum())
    model = estimator(config, X.shape[1] - 1, base_width)
    key = model.steps[-1][0] + "__sample_weight"
    return model.fit(X[indices], y[indices], **{key: weights})


def run(out):
    source = offline.SOURCE
    data.verify(source)
    train = data.read_jsonl(source / "sft_memory_first.jsonl") + data.read_jsonl(
        source / "stage2.jsonl"
    )
    dev = data.read_jsonl(source / data.DEV_PROMPTS)
    ids = json.loads((SPLIT / "split_manifest.json").read_text(encoding="utf8"))["ids"]
    assert {r["sample_id"] for r in train} == set(ids["train"]) and {
        r["sample_id"] for r in dev
    } == set(ids["validation"])
    silver = data.read_jsonl(SILVER / "usable507.jsonl")
    queue = {r["sample_id"] for r in data.read_jsonl(SCREEN)}
    weak = [
        dict(r, sample_id=r["provenance"]["longtutor_key"])
        for r in silver
        if r["sample_id"] not in queue
    ]
    blocked = {s.split("||")[0] for group in ids.values() for s in group}
    blocked.update(r["provenance"]["longtutor_key"].split("||")[0] for r in silver)
    group_keys = {
        k: {data.group_metadata(r)[k] for r in train + dev} for k in data.GROUP_FIELDS
    }
    weak = [
        r
        for r in weak
        if all(
            v not in group_keys[k]
            for k, v in data.group_metadata(r).items()
            if v is not None
        )
    ]
    records = train + dev + weak
    pairs = [unpack(r) for r in records]
    snapshots, audit = item_snapshots({month(cur) for cur, _ in pairs}, blocked)
    joblib.dump(snapshots, out / "irt.joblib")
    feats, cards = [], []
    for r, (current, history) in zip(records, pairs, strict=True):
        values, brief, width = features(current, history, snapshots[month(current)])
        feats.append(
            [question_history.stem(r), *[np.nan if v is None else v for v in values]]
        )
        cards.append(brief)
    X = np.array(feats, dtype=object)
    y = np.array(
        [data.assistant_target(r)["diagnosis"] for r in train]
        + [""] * len(dev)
        + [r["teacher_privileged"]["diagnosis"] for r in weak],
        dtype=object,
    )
    meta = [dict(data.group_metadata(r), index=i) for i, r in enumerate(train)]
    groups = np.zeros(len(train), dtype=int)
    for g, rows in enumerate(components(meta)):
        for row in rows:
            groups[row["index"]] = g
    folds = list(
        StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
            groups, y[: len(train)], groups
        )
    )
    weak_idx = np.arange(len(train) + len(dev), len(records))
    configs = [
        (family, s, w, p)
        for family, params in [("logistic", [0.25, 1.0]), ("tree", [2, 3])]
        for s in ("base", "type", "irt")
        for w in (0, 0.4)
        for p in params
    ]

    def select(splits, evaluation):
        scores = []
        for cfg in configs:
            preds = {}
            for a, b in splits:
                m = fit(cfg, X, y, a, weak_idx, width)
                preds.update(zip(b, m.predict(X[b]), strict=True))
            scores.append(
                f1_score(
                    y[evaluation].tolist(),
                    [preds[i] for i in evaluation],
                    labels=LABELS,
                    average="macro",
                )
            )
        return configs[int(np.argmax(scores))], scores

    best, scores = select(folds, np.arange(len(train)))
    data.write_json(
        out / "selection.json",
        {
            "best": best,
            "grid": list(zip(configs, scores)),
            "irt": audit,
            "weak_ids": [r["sample_id"] for r in weak],
            "silver_review_queue": len(queue),
        },
    )

    def emit(i, label, fold):
        return {
            "sample_id": records[i]["sample_id"],
            "prediction": label,
            "fold": fold,
            "card": cards[i],
        }

    # Nested recipe selection keeps each training card independent of its held-out labels.
    oof = []
    for fold, (a, b) in enumerate(folds):
        inner = StratifiedGroupKFold(3, shuffle=True, random_state=42)
        splits = [(a[x], a[z]) for x, z in inner.split(a, y[a], groups[a])]
        recipe, _ = select(splits, a)
        model = fit(recipe, X, y, a, weak_idx, width)
        oof.extend(
            dict(emit(i, label, fold), recipe=recipe)
            for i, label in zip(b, model.predict(X[b]), strict=True)
        )
    data.write_rows(out / "train_oof.jsonl", oof)
    final = fit(best, X, y, np.arange(len(train)), weak_idx, width)
    joblib.dump(final, out / "classifier.joblib")
    test = np.arange(len(train), len(train) + len(dev))
    pred = final.predict(X[test]).tolist()
    data.write_rows(
        out / "dev_predictions.jsonl",
        [emit(i, label, "dev") for i, label in zip(test, pred, strict=True)],
    )
    refs = {
        r["sample_id"]: r["target"]["diagnosis"]
        for r in data.read_jsonl(source / data.DEV_REFERENCES)
    }
    truth = [refs[r["sample_id"]] for r in dev]
    nested = {r["sample_id"]: r["prediction"] for r in oof}
    controls = {}
    for name, cfg in [
        ("without_silver", (best[0], best[1], 0, best[3])),
        ("base_features", (best[0], "base", best[2], best[3])),
        ("with_irt", (best[0], "irt", best[2], best[3])),
    ]:
        control = fit(cfg, X, y, np.arange(len(train)), weak_idx, width)
        other = control.predict(X[test]).tolist()
        controls[name] = offline.summary(truth, other)
        data.write_rows(
            out / (name + ".jsonl"),
            [
                {"sample_id": records[i]["sample_id"], "prediction": v}
                for i, v in zip(test, other, strict=True)
            ],
        )
    report = {
        "development": offline.summary(truth, pred),
        "controls": controls,
        "nested_cv": offline.summary(
            y[: len(train)].tolist(), [nested[r["sample_id"]] for r in train]
        ),
        "config": best,
        "gold_train": len(train),
        "silver_eligible": len(weak),
        "hashes": {
            p.name: data.digest(p)
            for p in [
                *FILES,
                SCREEN,
                SILVER / "usable507.jsonl",
                Path(__file__),
                source / "manifest.json",
                out / "train_oof.jsonl",
                out / "dev_predictions.jsonl",
                out / "classifier.joblib",
                out / "irt.joblib",
            ]
        },
    }
    data.write_json(out / "report.json", report)
    print(report["development"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        run(out)
