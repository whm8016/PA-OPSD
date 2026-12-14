"""Rank earlier raw records using train-only cited question IDs and freeze a 140-case prompt."""

import argparse
import math
import shutil
from collections import Counter
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression

from scripts.experiments.opd_evolver import (
    citation_prompt,
    conditional_packet,
    matrix_prompt,
)
from scripts.experiments.opd_evolver import conditional_memory as mem
from scripts.experiments.study_cards import question_pairs as pairs


def candidates(row):
    current = row["question_info"]
    q, tags, tasks, grams, ending = pairs.item(current)
    history = row["history_info"]
    counts = Counter(mem.fields(text)["qid"] for text in history)
    found = []
    for pos, raw in enumerate(history, 1):
        h, ht, acts, hg, he = pairs.item(raw)
        gap = (q["date"] - h["date"]).total_seconds() / 86400
        if (
            gap <= 0
            or counts[h["qid"]] != 1
            or h["qid"] == q["qid"]
            or h["result"] not in ("正确", "错误")
        ):
            continue
        overlap = len(tags & ht)
        if not overlap:
            continue
        features = [
            pairs.similarity(tags, ht),
            overlap,
            pairs.similarity(grams, hg),
            pairs.similarity(ending, he),
            pairs.similarity(tasks, acts),
            int(h["result"] == "正确"),
            math.log1p(gap),
            pos / 199,
            int(tags == ht),
            int(tasks == acts and bool(tasks)),
        ]
        found.append((pos, h["qid"], features))
    return found


def select(model, records):
    if not records:
        return []
    scores = model.decision_function([r[2] for r in records])
    return sorted(
        [
            records[i]
            for i in sorted(
                range(len(records)),
                key=lambda i: (scores[i], records[i][0]),
                reverse=True,
            )[:3]
        ]
    )


def fit(ranksets, refs, ids):
    features, labels, weights = [], [], []
    for k in ids:
        items = ranksets[k]
        target = [qid in refs[k] for _, qid, _ in items]
        if not any(target):
            continue
        for rec, hit in zip(items, target, strict=True):
            features.append(rec[2])
            labels.append(hit)
            weights.append(1 / target.count(hit))
    return LogisticRegression(C=1, max_iter=500, random_state=42).fit(
        features, labels, sample_weight=weights
    )


def prepare(out, tokenizer):
    out.mkdir(parents=True, exist_ok=False)
    train, rows = mem.packet(
        mem.TRAIN, "f19ded5411fc6b4bda4a306abecdc41c78509d27e7c84038af43ef41c4925d00"
    )
    gold = mem.ar.prediction_rows(
        mem.checked(mem.TRAIN / "gold.jsonl", train["files"]["gold.jsonl"]),
        train["ids"],
    )
    refs = {k: citation_prompt.mentioned(r["reason"]) for k, r in gold.items()}
    sets = {k: candidates(r) for k, r in rows.items()}
    folds = {
        r["id"]: r["fold"]
        for r in mem.ar.rows(mem.ROOT / "question_pairs_20261211_r2/oof.jsonl")
    }
    assert folds.keys() == sets.keys()
    check = []
    for fold in range(5):
        model = fit(sets, refs, [k for k in rows if folds[k] != fold])
        for k in rows:
            if folds[k] != fold:
                continue
            selected = [r[1] for r in select(model, sets[k])]
            check.append(
                {
                    "id": k,
                    "fold": fold,
                    "mentioned": sorted(refs[k]),
                    "eligible": sorted(refs[k] & {r[1] for r in sets[k]}),
                    "selected": selected,
                    "hit": bool(refs[k] & set(selected)),
                }
            )
    mem.ar.write_rows(out / "train_oof.jsonl", check)
    model = fit(sets, refs, list(rows))
    joblib.dump(model, out / "ranker.joblib")
    dev, rows = mem.packet(
        mem.DEV, "4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861"
    )
    if set(train["ids"]) & set(dev["ids"]):
        raise ValueError("Overlapping IDs")

    def render(row):
        picks = select(model, candidates(row))
        text = matrix_prompt.advice(row)
        if picks:
            text += "\n自动检索到的严格在先作答原文。请比较两题的具体操作，并留意先前答对或答错分别支持什么判断。\n"
            text += "\n\n".join(
                f"历史第{p}条\n" + row["history_info"][p - 1] for p, _, _ in picks
            )
        return text

    mem.ar.write_rows(
        out / "retrieved.jsonl",
        (
            {
                "id": k,
                "positions": [p for p, _, _ in select(model, candidates(rows[k]))],
            }
            for k in dev["ids"]
        ),
    )
    mem.ar.write_rows(
        out / "decisions_before_answers.jsonl",
        ({"id": k, "active": True, "text": render(rows[k])} for k in dev["ids"]),
    )
    control = mem.ROOT / "matrix_prompt_20261211_r2"
    binding = mem.ar.read_json(control / "packet/binding.json")
    shutil.copyfile(
        mem.checked(control / "card140.jsonl", binding["control"]),
        out / "card140.jsonl",
    )
    conditional_packet.prepare(out, tokenizer, out / "packet", experience_for=render)
    path = out / "packet/binding.json"
    b = mem.ar.read_json(path)
    b.update(
        rule="Train420 cited retrieval, top three strictly earlier shared-concept records, plus matrix card",
        success="More than 100 correct on 140 frozen model replies, no label overrides",
    )
    mem.ar.write_json(path, b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("tokenizer", type=Path)
    args = p.parse_args()
    prepare(args.out, args.tokenizer)
