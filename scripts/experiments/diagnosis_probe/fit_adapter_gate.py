"""Fit a switch between the frozen base and its final OPSD adapter on train replay."""

from collections import Counter

import numpy as np
from sklearn.tree import DecisionTreeRegressor, export_text

from scripts.experiments.diagnosis_probe import history_pairs
from scripts.experiments.study_cards.trajectory import make_card


def features(row):
    card = make_card(row["question_info"], row["history_info"])
    return {**card["base"], **card["extra"]}


def matrix(rows, names):
    return [[-1.0 if r[n] is None else r[n] for n in names] for r in rows]


def fit(dev_rows, ids):
    train = history_pairs.load("train")
    if train.keys() & set(ids):
        raise ValueError("Development record in switch fit")
    x, y, labels = [], [], []
    for row, gold, base, opsd in train.values():
        x.append(features(row))
        y.append(int(opsd == gold) - int(base == gold))
        labels.append(gold)
    counts = Counter(labels)
    names = sorted(x[0])
    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=35, random_state=42)
    tree.fit(matrix(x, names), y, sample_weight=[1 / counts[lbl] for lbl in labels])
    scores = tree.predict(matrix([features(r) for r in dev_rows], names))
    choices = {
        k: "op420" if v > 0 else "base" for k, v in zip(ids, scores, strict=True)
    }
    return choices, {
        "train": list(train),
        "target_counts": dict(Counter(y)),
        "by_class": dict(counts),
        "feature_order": names,
        "tree": export_text(tree, feature_names=names, decimals=8),
        "thresholds": tree.tree_.threshold.tolist(),
        "feature_ids": tree.tree_.feature.tolist(),
        "left": tree.tree_.children_left.tolist(),
        "right": tree.tree_.children_right.tolist(),
        "value": tree.tree_.value.ravel().tolist(),
        "finite": bool(np.isfinite(scores).all()),
    }
