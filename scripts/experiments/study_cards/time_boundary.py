"""Audit raw XES order and fit grouped diagnosis alternatives under two time boundaries."""

import argparse
import csv
import itertools
import json
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from scripts.build_pa_opsd_gold_split import components
from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.diagnosis_probe import (
    baseline_summary,
    offline,
    question_history,
)
from scripts.experiments.gold_evidence_first import data
from scripts.experiments.study_cards import classifier_content as cc
from scripts.experiments.study_cards.pilot import REPRO

OLD = Path("outputs/pa_opsd/classifier_content_20261211_r2")
ORIGINAL = Path("outputs/pa_opsd/history_question_baselines/text/dev_predictions.jsonl")
PRIOR = Path("outputs/pa_opsd/study_cards/trajectory_20261208_r3/predictions.jsonl")
SEQUENCES = REPRO / "upstream/data/XES3G5M/sequences_long.jsonl"
RAW = cc.FILES[1]


def compact(record):
    elapsed = record["date"].replace(tzinfo=timezone.utc) - datetime(
        1970, 1, 1, tzinfo=timezone.utc
    )
    milliseconds = (
        elapsed.days * 86400000 + elapsed.seconds * 1000 + elapsed.microseconds // 1000
    )
    return record["qid"], int(record["result"] == "正确"), milliseconds


def verify_order(records):
    users = {r["sample_id"].split("||")[0] for r in records}
    raw = {}
    with RAW.open(encoding="utf8") as src:
        for row in csv.DictReader(src):
            if row["uid"] in users:
                assert row["uid"] not in raw
                raw[row["uid"]] = list(
                    zip(
                        row["questions"].split(","),
                        map(int, row["responses"].split(",")),
                        map(int, row["timestamps"].split(",")),
                        strict=True,
                    )
                )
    upstream = {}
    for line in SEQUENCES.open(encoding="utf8"):
        item = json.loads(line)
        if str(item["uid"]) in users:
            upstream[str(item["uid"])] = [
                (str(i["question"]), int(i["response"]), i["timestamp"])
                for i in item["sequence"]
            ]
    result = []
    for r in records:
        uid = r["sample_id"].split("||")[0]
        seq = raw[uid]
        end = max(i for i, event in enumerate(seq) if event[1] == 0)
        window = seq[end - 199 : end + 1]
        cur, hist = cc.unpack(r)
        parsed = [fields(s) for s in [*hist, cur]]
        assert all(x["result"] in {"正确", "错误"} for x in parsed)
        assert window == [compact(p) for p in parsed]
        assert upstream[uid] == [
            (p["qid"], int(p["result"] == "正确"), p["date"].isoformat())
            for p in parsed
        ]
        assert len(window) == 200 and all(
            a[2] <= b[2] for a, b in itertools.pairwise(window)
        )
        same = [i for i, v in enumerate(window[:-1]) if v[2] == window[-1][2]]
        related = [
            i for i in same if set(parsed[i]["concepts"]) & set(parsed[-1]["concepts"])
        ]
        result.append(
            {
                "id": r["sample_id"],
                "qid": window[-1][0],
                "raw_current_index": end,
                "same_positions": [i + 1 for i in same],
                "same_related": [i + 1 for i in related],
                "same_qid_positions": [
                    i + 1 for i in same if window[i][0] == window[-1][0]
                ],
                "after_current_same_timestamp": sum(
                    v[2] == window[-1][2] for v in seq[end + 1 :]
                ),
                "same_right": sum(window[i][1] for i in same),
                "same_wrong": sum(1 - window[i][1] for i in same),
            }
        )
    return result


@lru_cache(maxsize=24000)
def grams(body):
    txt = re.sub(r"question_\d+-image_\d+|[\d\s$]+", "", body)
    return set(itertools.pairwise(txt))


def matrix_row(r, policy):
    cur, history = cc.unpack(r)
    current = fields(cur)
    stem = question_history.stem(r)
    hist = [
        h
        for h in history
        if policy == "official" or fields(h)["date"] < current["date"]
    ]
    basic = offline.history_statistics(hist, cur)
    feature = dict(basic)
    relevant = []
    for h in hist:
        past = fields(h)
        overlap = set(past["concepts"]) & set(current["concepts"])
        if not overlap:
            continue
        body = h.split("\n", 1)[1].split("\n知识点:")[0]
        a, b = grams(stem), grams(body)
        relevant.append(
            (
                past,
                len(a & b) / max(1, len(a | b)),
                (current["date"] - past["date"]).total_seconds() / 86400,
                past["result"] == "正确",
            )
        )
    for name, subset in [
        (
            "末级",
            [
                v
                for v in relevant
                if current["concepts"] and current["concepts"][-1] in v[0]["concepts"]
            ],
        ),
        ("七日", [v for v in relevant if v[2] < 7]),
        ("题面最接近三条", sorted(relevant, key=lambda v: (-v[1], v[2]))[:3]),
    ]:
        feature[name + "数量"] = len(subset)
        feature[name + "平滑正确率"] = (1 + sum(v[3] for v in subset)) / (
            2 + len(subset)
        )
    for right, name in [(True, "正确"), (False, "错误")]:
        subset = [v for v in relevant if v[3] == right]
        feature[name + "题最高相似"] = max((v[1] for v in subset), default=None)
        feature[name + "最近间隔"] = (
            np.log1p(min(v[2] for v in subset)) if subset else None
        )
    if policy == "official":
        tie = [v for v in relevant if v[2] == 0]
        feature["同刻相关数"] = len(tie)
        feature["同刻相关正确数"] = sum(v[3] for v in tie)
    return stem, feature, len(basic)


def grouped(groups, y, indices, n):
    cv = StratifiedGroupKFold(n, shuffle=True, random_state=42)
    return [
        (indices[a], indices[b])
        for a, b in cv.split(indices, y[indices], groups[indices])
    ]


def model_fit(X, y, indices, width, c):
    model = cc.estimator(("logistic", "base", 0, c), X.shape[1] - 1, width)
    model.steps[-1][1].set_params(class_weight="balanced")
    return model.fit(X[indices], y[indices])


def select(X, y, panels, candidates):
    scores = []
    for width, c in candidates:
        truth, pred = [], []
        for a, b in panels:
            m = model_fit(X, y, a, width, c)
            truth.extend(y[b])
            pred.extend(m.predict(X[b]))
        scores.append(f1_score(truth, pred, labels=cc.LABELS, average="macro"))
    return candidates[int(np.argmax(scores))], scores


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    src = offline.SOURCE
    data.verify(src)
    tr = data.read_jsonl(src / "sft_memory_first.jsonl") + data.read_jsonl(
        src / "stage2.jsonl"
    )
    dev = data.read_jsonl(src / data.DEV_PROMPTS)
    rows = tr + dev
    ids = [r["sample_id"] for r in rows]
    assert (
        len(rows) == len(set(ids)) == 700
        and len(dev) == 140
        and not any(data.overlaps(tr, dev).values())
    )
    audit = verify_order(rows)
    data.write_rows(out / "source_alignment.jsonl", audit)
    y = np.array([data.assistant_target(r)["diagnosis"] for r in tr])
    groups = np.zeros(len(tr), dtype=int)
    for g, component in enumerate(
        components([dict(data.group_metadata(r), index=i) for i, r in enumerate(tr)])
    ):
        for item in component:
            groups[item["index"]] = g
    train = np.arange(len(tr))
    test = np.arange(len(tr), len(rows))
    folds = grouped(groups, y, train, 5)
    current = {r["id"]: r for r in data.read_jsonl(OLD / "paired.jsonl")}
    dev_preds = {"previous": [current[ids[i]]["dev_predictions"] for i in test]}
    archived = {r["sample_id"]: r for r in data.read_jsonl(PRIOR) if r["fold"] == 5}
    selection = {}
    matrices = {}
    for policy in ("strict", "official"):
        cases = [matrix_row(r, policy) for r in rows]
        basic = cases[0][2]
        names = list(cases[0][1])
        X = np.array(
            [
                [s, *[np.nan if v is None else v for v in f.values()]]
                for s, f, _ in cases
            ],
            dtype=object,
        )
        matrices[policy] = X
        candidates = [(w, c) for w in (basic, len(names)) for c in (0.1, 0.4, 1.0, 4.0)]
        best, scores = select(X, y, folds, candidates)
        nested = {}
        for a, b in folds:
            inner, _ = select(X, y, grouped(groups, y, a, 3), candidates)
            nested.update(zip(b, model_fit(X, y, a, *inner).predict(X[b]), strict=True))
        selection[policy] = {
            "best": best,
            "names": names,
            "grid": list(zip(candidates, scores)),
            "nested": offline.summary(y.tolist(), [nested[i] for i in train]),
        }
        for n in (420, 560):
            model = model_fit(X, y, train[:n], basic, 1.0)
            dev_preds[f"{policy}{n}"] = model.predict(X[test]).tolist()
            if n == 420:
                assert dev_preds[f"{policy}{n}"] == [
                    archived[ids[i]]["baseline" if policy == "strict" else "official"]
                    for i in test
                ]
        model = model_fit(X, y, train, *best)
        joblib.dump(model, out / (policy + ".joblib"))
        dev_preds[policy] = model.predict(X[test]).tolist()
    # Intervention at prediction only, with identical train-time model and feature layout.
    orig = model_fit(matrices["official"], y, train[:420], 10, 1.0)
    ablated = matrices["official"][test].copy()
    ablated[:, :11] = matrices["strict"][test, :11]
    dev_preds["official420_mask_at_readout"] = orig.predict(ablated).tolist()
    check = {
        r["sample_id"]: r["predictions"]["both"] for r in data.read_jsonl(ORIGINAL)
    }
    assert dev_preds["official420"] == [check[ids[i]] for i in test]
    joblib.dump(orig, out / "official420.joblib")
    data.write_rows(
        out / "folds.jsonl",
        [
            {"id": ids[i], "fold": f, "group": int(groups[i])}
            for f, (_, b) in enumerate(folds)
            for i in b
        ],
    )
    data.write_json(out / "selection.json", selection)
    refs = {
        r["sample_id"]: r["target"] for r in data.read_jsonl(src / data.DEV_REFERENCES)
    }
    truth = [refs[ids[i]]["diagnosis"] for i in test]
    qids = [audit[i]["qid"] for i in test]
    paired = [
        dict(audit[i], gold=truth[j], **{k: p[j] for k, p in dev_preds.items()})
        for j, i in enumerate(test)
    ]
    data.write_rows(out / "paired.jsonl", paired)

    def tally(items):
        return {
            "rows": len(items),
            "tied": sum(bool(r["same_positions"]) for r in items),
            "events": sum(len(r["same_positions"]) for r in items),
            "related": sum(bool(r["same_related"]) for r in items),
            "same_qid": sum(bool(r["same_qid_positions"]) for r in items),
            "later_ties": sum(bool(r["after_current_same_timestamp"]) for r in items),
        }

    data.write_json(
        out / "summary.json",
        {
            "audit": {"train": tally(audit[:560]), "dev": tally(audit[560:])},
            "scores": {k: offline.summary(truth, p) for k, p in dev_preds.items()},
            "paired": {
                k: baseline_summary.paired_delta(
                    qids, truth, dev_preds[a], dev_preds[b]
                )
                for k, a, b in [
                    ("boundary", "strict420", "official420"),
                    ("official_gain", "official420", "official"),
                    ("strict_gain", "previous", "strict"),
                ]
            },
            "source_hashes": {
                str(p): data.digest(p)
                for p in [
                    Path(__file__),
                    RAW,
                    SEQUENCES,
                    src / data.MANIFEST,
                    PRIOR,
                    OLD / "paired.jsonl",
                ]
            },
        },
    )
    data.write_rows(
        out / "migration.jsonl",
        [
            dict(
                paired[j],
                current=cc.unpack(dev[j])[0],
                reference_reason=refs[ids[i]]["reason"],
                statistics={
                    k: dict(
                        zip(
                            selection[k]["names"],
                            [
                                None if np.isnan(v) else v
                                for v in X[i, 1:].astype(float)
                            ],
                            strict=True,
                        )
                    )
                    for k, X in matrices.items()
                },
            )
            for j, i in enumerate(test)
            if truth[j] == "Transfer Deficit"
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    with threadpool_limits(limits=1):
        run(p.parse_args().out)
