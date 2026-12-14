"""Training-only choice of transfer operating point and format-change features."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.study_cards import time_boundary as tb


def vector(r, policy):
    text, features, _ = tb.matrix_row(r, policy)
    cur, history = tb.cc.unpack(r)
    current = fields(cur)
    target_type = tb.cc.kind(cur)[0]
    leaf = current["concepts"][-1:]
    for scope in ("any", "leaf"):
        hits = []
        for line in history:
            past = fields(line)
            if policy == "strict" and past["date"] >= current["date"]:
                continue
            if not set(past["concepts"]) & set(current["concepts"]):
                continue
            if scope == "leaf" and not set(leaf) & set(past["concepts"]):
                continue
            hits.append(
                (
                    past["result"] == "正确",
                    tb.cc.kind(line)[0] == target_type,
                    (current["date"] - past["date"]).total_seconds() / 86400,
                )
            )
        near = [v for v in hits if v[2] < 4]
        for same, name in [(True, "同格式"), (False, "跨格式")]:
            group = [v for v in near if v[1] == same]
            features[scope + name + "近期数量"] = np.log1p(len(group))
            features[scope + name + "近期正确率"] = (1 + sum(v[0] for v in group)) / (
                2 + len(group)
            )
        features[scope + "跨格式成功且同格式无成功"] = any(
            y and not s for y, s, _ in near
        ) and not any(y and s for y, s, _ in near)
    return [text, *[np.nan if v is None else v for v in features.values()]], list(
        features
    )


def select(X, y, folds, widths):
    best_score = -1
    for width in widths:
        for c in (0.4, 1.0, 4.0):
            labels, logits = [], []
            for a, b in folds:
                m = tb.model_fit(X, y, a, width, c)
                labels.extend(y[b])
                logits.extend(m.decision_function(X[b]))
            classes = m.classes_
            for offset in (0, 0.3, 0.6, 1.0):
                bias = (classes == "Transfer Deficit") * offset
                pred = classes[(np.asarray(logits) + bias).argmax(axis=1)]
                score = f1_score(labels, pred, labels=tb.cc.LABELS, average="macro")
                if score > best_score:
                    best_score = score
                    best = (width, c, offset)
    return best, best_score


def predict(model, X, offset):
    return model.classes_[
        (
            model.decision_function(X) + (model.classes_ == "Transfer Deficit") * offset
        ).argmax(axis=1)
    ]


def run(out, first):
    src = tb.offline.SOURCE
    tb.data.verify(src)
    tr = tb.data.read_jsonl(src / "sft_memory_first.jsonl") + tb.data.read_jsonl(
        src / "stage2.jsonl"
    )
    dev = tb.data.read_jsonl(src / tb.data.DEV_PROMPTS)
    groups = np.zeros(len(tr), dtype=int)
    for g, component in enumerate(
        tb.components(
            [dict(tb.data.group_metadata(r), index=i) for i, r in enumerate(tr)]
        )
    ):
        for r in component:
            groups[r["index"]] = g
    train = np.arange(len(tr))
    y = np.array([tb.data.assistant_target(r)["diagnosis"] for r in tr])
    folds = tb.grouped(groups, y, train, 5)
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    for policy in ("official", "strict"):
        values = [vector(r, policy) for r in [*tr, *dev]]
        names = values[0][1]
        X = np.array([v[0] for v in values], dtype=object)
        widths = (10, len(names) - 10, len(names))
        best, score = select(X, y, folds, widths)
        m = tb.model_fit(X, y, train, *best[:2])
        joblib.dump(m, out / (policy + ".joblib"))
        pred = predict(m, X[len(tr) :], best[2]).tolist()
        oof = {}
        for a, b in folds:
            inner, _ = select(X, y, tb.grouped(groups, y, a, 3), widths)
            model = tb.model_fit(X, y, a, *inner[:2])
            oof.update(zip(b, predict(model, X[b], inner[2]), strict=True))
        tb.data.write_rows(
            out / (policy + ".jsonl"),
            [
                {"id": r["sample_id"], "prediction": p}
                for r, p in zip(dev, pred, strict=True)
            ],
        )
        report[policy] = {
            "width_c_transfer_offset": best,
            "training_selected_f1": score,
            "features": names,
            "nested": tb.offline.summary(y.tolist(), [oof[i] for i in train]),
        }
    tb.data.write_json(out / "selection.json", report)
    paired = tb.data.read_jsonl(first / "paired.jsonl")
    for policy, entry in report.items():
        predictions = tb.data.read_jsonl(out / (policy + ".jsonl"))
        assert [r["id"] for r in predictions] == [r["id"] for r in paired]
        pred = [r["prediction"] for r in predictions]
        truth = [r["gold"] for r in paired]
        entry["development"] = tb.offline.summary(truth, pred)
        old = [r["official420" if policy == "official" else "previous"] for r in paired]
        entry["paired"] = tb.baseline_summary.paired_delta(
            [r["qid"] for r in paired], truth, old, pred
        )
    tb.data.write_json(out / "summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("first", type=Path)
    with threadpool_limits(limits=1):
        args = p.parse_args()
        run(args.out, args.first)
