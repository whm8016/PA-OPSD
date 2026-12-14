"""Read the last 199 strictly earlier XES events directly, independent of tie count."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.build_longtutor_xes_history import chs
from scripts.experiments.study_cards import time_boundary as tb


def run(out, comparison):
    out.mkdir(parents=True, exist_ok=False)
    src = tb.offline.SOURCE
    tr = tb.data.read_jsonl(src / "sft_memory_first.jsonl") + tb.data.read_jsonl(
        src / "stage2.jsonl"
    )
    dev = tb.data.read_jsonl(src / tb.data.DEV_PROMPTS)
    rows = tr + dev
    users = {r["sample_id"].split("||")[0] for r in rows}
    raw = {}
    with tb.RAW.open(encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            if r["uid"] in users:
                raw[r["uid"]] = list(
                    zip(
                        r["questions"].split(","),
                        map(int, r["responses"].split(",")),
                        map(int, r["timestamps"].split(",")),
                        strict=True,
                    )
                )
    bank = {
        r["id"]: r["info"]
        for r in tb.data.read_jsonl(tb.SEQUENCES.with_name("questions.jsonl"))
    }
    rebuilt = []
    manifest = []
    for r in rows:
        key = r["sample_id"]
        current, hist = tb.cc.unpack(r)
        cutoff = tb.compact(tb.fields(current))[-1]
        seq = raw[key.split("||")[0]]
        end = max(i for i, event in enumerate(seq) if event[1] == 0)
        if seq[end] != tb.compact(tb.fields(current)):
            raise ValueError("Current XES event mismatch")
        prior = [(i, q, y, t) for i, (q, y, t) in enumerate(seq[:end]) if t < cutoff][
            -199:
        ]
        new_hist = [
            chs._render_qinfo_str(
                bank[q],
                {
                    "question": q,
                    "response": y,
                    "timestamp": datetime.fromtimestamp(t / 1000, timezone.utc)
                    .replace(tzinfo=None)
                    .isoformat(),
                },
            )
            for _, q, y, t in prior
        ]
        visible = [h for h in hist if tb.compact(tb.fields(h))[-1] < cutoff]
        if visible and new_hist[-len(visible) :] != visible:
            raise ValueError(
                "Reconstructed public text differs from the official history"
            )
        public = r["messages"][1]["content"]
        assert public.startswith(
            "### INTERACTION HISTORY\n"
            + "\n\n".join(hist)
            + "\n\n### CURRENT QUESTION\n"
        )
        new = (
            "### INTERACTION HISTORY\n"
            + "\n\n".join(new_hist)
            + "\n\n### CURRENT QUESTION\n"
            + public.split("\n\n### CURRENT QUESTION\n", 1)[1]
        )
        rebuilt.append(
            {
                "sample_id": key,
                "messages": [r["messages"][0], {"role": "user", "content": new}],
            }
        )
        manifest.append(
            {
                "id": key,
                "previous_count": len(visible),
                "actual_count": len(prior),
                "first_raw_index": prior[0][0] if prior else None,
                "last_raw_index": prior[-1][0] if prior else None,
            }
        )
    tb.data.write_rows(out / "manifests.jsonl", manifest)
    feats = [tb.matrix_row(r, "strict") for r in rebuilt]
    X = np.array(
        [[s, *[np.nan if v is None else v for v in d.values()]] for s, d, _ in feats],
        dtype=object,
    )
    y = np.array([tb.data.assistant_target(r)["diagnosis"] for r in tr])
    train = np.arange(len(tr))
    groups = np.zeros(len(tr), dtype=int)
    for g, component in enumerate(
        tb.components(
            [dict(tb.data.group_metadata(r), index=i) for i, r in enumerate(tr)]
        )
    ):
        for row in component:
            groups[row["index"]] = g
    folds = tb.grouped(groups, y, train, 5)
    candidates = [(w, c) for w in (10, len(feats[0][1])) for c in (0.1, 0.4, 1.0, 4.0)]
    best, scores = tb.select(X, y, folds, candidates)
    model = tb.model_fit(X, y, train, *best)
    joblib.dump(model, out / "strict_refilled.joblib")
    nested = {}
    for a, b in folds:
        sel, _ = tb.select(X, y, tb.grouped(groups, y, a, 3), candidates)
        nested.update(zip(b, tb.model_fit(X, y, a, *sel).predict(X[b]), strict=True))
    pred = model.predict(X[len(tr) :]).tolist()
    tb.data.write_rows(
        out / "predictions.jsonl",
        [
            {"id": r["sample_id"], "prediction": v}
            for r, v in zip(dev, pred, strict=True)
        ],
    )
    paired = tb.data.read_jsonl(comparison / "paired.jsonl")
    assert [r["sample_id"] for r in dev] == [r["id"] for r in paired]
    truth = [r["gold"] for r in paired]
    plain = tb.model_fit(X, y, train, 10, 1.0).predict(X[len(tr) :]).tolist()
    tb.data.write_json(
        out / "summary.json",
        {
            "config": best,
            "grid": list(zip(candidates, scores)),
            "nested": tb.offline.summary(y.tolist(), [nested[i] for i in train]),
            "development": tb.offline.summary(truth, pred),
            "refilled_ten_feature_control": tb.offline.summary(truth, plain),
            "paired_previous": tb.baseline_summary.paired_delta(
                [r["qid"] for r in paired], truth, [r["previous"] for r in paired], pred
            ),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("comparison", type=Path)
    with threadpool_limits(limits=1):
        args = p.parse_args()
        run(args.out, args.comparison)
