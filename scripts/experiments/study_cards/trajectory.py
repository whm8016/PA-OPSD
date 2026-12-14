"""Compare a public-history trajectory card with the same question + ten-statistic classifier."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from scripts.build_pa_opsd_gold_split import components
from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.diagnosis_probe import (
    baseline_summary,
    offline,
    question_history,
)
from scripts.experiments.gold_evidence_first import data
from scripts.experiments.study_cards.pilot import (
    REPRO,
    SPLIT,
    digest,
    history_key,
    rows,
)


def make_card(current_text, history):
    current = fields(current_text)
    tags = set(current["concepts"])
    prior, hits = [], []
    tied = 0
    for position, text in enumerate(history, 1):
        past = fields(text)
        if not past["date"] or not current["date"] or past["date"] > current["date"]:
            raise ValueError("Invalid chronology")
        if past["date"] == current["date"]:
            tied += 1
            continue
        prior.append(text)
        past_tags = set(past["concepts"])
        shared = tags & past_tags
        if shared and past["result"] in ("正确", "错误"):
            hits.append(
                {
                    "pos": position,
                    "qid": past["qid"],
                    "right": past["result"] == "正确",
                    "days": (current["date"] - past["date"]).total_seconds() / 86400,
                    "similarity": len(shared) / len(tags | past_tags),
                    "shared": sorted(shared),
                }
            )
    hits.sort(key=lambda h: (h["days"], h["pos"]))
    extra = {}
    evidence = {}
    for result, name in ((True, "正确"), (False, "错误")):
        selected = [h for h in hits if h["right"] == result]
        extra["距最近" + name + "对数天数"] = (
            math.log1p(selected[0]["days"]) if selected else None
        )
        extra["最高" + name + "知识点重合度"] = max(
            (h["similarity"] for h in selected), default=None
        )
        if selected:
            evidence["最近" + name] = selected[0]
            evidence["最相似" + name] = max(selected, key=lambda h: h["similarity"])
    for days in (1, 7, 30):
        weights = [
            h["similarity"] * math.exp(-math.log(2) * h["days"] / days) for h in hits
        ]
        right = sum(w for w, h in zip(weights, hits, strict=True) if h["right"])
        extra[f"{days}天半衰期平滑正确率"] = (1 + right) / (2 + sum(weights))
    return {
        "base": offline.history_statistics(prior, current_text),
        "extra": extra,
        "evidence": evidence,
        "ties": tied,
        "related": len(hits),
    }


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    source = offline.SOURCE
    data.verify(source)
    filenames = [
        "sft_memory_first.jsonl",
        "stage2.jsonl",
        data.DEV_PROMPTS,
        data.DEV_REFERENCES,
    ]
    train, stage, dev, refs = [data.read_jsonl(source / name) for name in filenames]
    pool = train + stage
    prompts = pool + dev
    ids = [r["sample_id"] for r in prompts]
    split_path = SPLIT / "split_manifest.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))["ids"]
    if (len(train), len(stage), len(dev), len(set(ids))) != (420, 140, 140, 700):
        raise ValueError("Unexpected sample manifest")
    if set(ids[:560]) != set(split["train"]) or set(ids[560:]) != set(
        split["validation"]
    ):
        raise ValueError("Frozen split mismatch")
    if any(data.overlaps(pool, dev).values()):
        raise ValueError("Development overlaps training")
    visible = {r["sample_id"]: r["messages"][1]["content"] for r in prompts}
    cards = {}
    raw = REPRO / "gold_inputs.jsonl"
    for sample in rows(raw):
        key = history_key(sample)
        if key in visible:
            if key in cards:
                raise ValueError("Duplicate history")
            current, history = sample["question_info"], sample["history_info"][-200:]
            prefix = "### INTERACTION HISTORY\n" + "\n\n".join(history)
            prefix += "\n\n### CURRENT QUESTION\n" + current + "\n\n"
            if not visible[key].startswith(prefix):
                raise ValueError(f"Frozen prompt and public history differ for {key}")
            card = make_card(current, history)
            card["official_base"] = offline.history_statistics(history, current)
            lines = [
                "本题相关且严格早于当前作答的已判分记录共"
                + str(card["related"])
                + "条。"
            ]
            for name, h in card["evidence"].items():
                lines.append(
                    f"{name}：历史第{h['pos']}条，题号{h['qid']}，距本题{h['days']:.3f}天，"
                    + "共同知识点为"
                    + "、".join(h["shared"])
                    + "。"
                )
            for days in (1, 7, 30):
                value = card["extra"][f"{days}天半衰期平滑正确率"]
                lines.append(f"按{days}天半衰期加权的平滑正确率为{value:.1%}（无记录时取50%）。")
            card["text"] = "\n".join(lines)
            cards[key] = card
    if cards.keys() != visible.keys():
        raise ValueError("Missing history")
    data.write_rows(out / "cards.jsonl", (dict(sample_id=k, **cards[k]) for k in ids))
    ref = {r["sample_id"]: r["target"]["diagnosis"] for r in refs}
    if ref.keys() != set(ids[560:]):
        raise ValueError("Development reference mismatch")
    gold = np.array(
        [data.assistant_target(r)["diagnosis"] for r in pool]
        + [ref[k] for k in ids[560:]]
    )
    texts = np.array([question_history.stem(r) for r in prompts])
    matrices = {}
    for arm, keys in (
        ("baseline", ("base",)),
        ("card", ("base", "extra")),
        ("official", ("official_base",)),
        ("official_card", ("official_base", "extra")),
    ):
        matrices[arm] = np.array(
            [[v for k in keys for v in cards[i][k].values()] for i in ids], dtype=float
        )
    meta = [dict(data.group_metadata(r), index=i) for i, r in enumerate(prompts)]
    groups = np.zeros(560, dtype=int)
    for i, group in enumerate(components(meta[:560])):
        for row in group:
            groups[row["index"]] = i
    seed = 42
    folds = list(
        StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(
            groups, gold[:560], groups
        )
    )
    predictions = []
    for fold, (fit, held) in enumerate(folds + [(np.arange(420), np.arange(560, 700))]):
        if fold < 5 and set(groups[fit]) & set(groups[held]):
            raise ValueError("Fold leakage")
        result = {
            arm: question_history.predict(texts, matrix, gold, fit, held)["both"]
            for arm, matrix in matrices.items()
        }
        for j, i in enumerate(held):
            predictions.append(
                dict(
                    sample_id=ids[i],
                    qid=meta[i]["qid"],
                    gold=gold[i],
                    fold=fold,
                    **{arm: values[j] for arm, values in result.items()},
                )
            )
    data.write_rows(out / "predictions.jsonl", predictions)
    report = {
        "seed": seed,
        "sklearn": sklearn.__version__,
        "fold5_fit_ids": ids[:420],
        "cv_groups": len(set(groups)),
        "inputs_sha256": {
            str(p): digest(p)
            for p in [
                raw,
                split_path,
                Path(__file__),
                *[source / name for name in filenames],
            ]
        },
    }
    for name, records, expected in (
        ("cv560", predictions[:560], set(ids[:560])),
        ("dev140", predictions[560:], set(ids[560:])),
    ):
        if {r["sample_id"] for r in records} != expected or len(records) != len(
            expected
        ):
            raise ValueError("Incomplete paired output")
        y = [r["gold"] for r in records]
        report[name] = {}
        for pair, left, right in (
            ("strict", "baseline", "card"),
            ("official_history", "official", "official_card"),
        ):
            a, b = ([r[arm] for r in records] for arm in (left, right))
            report[name][pair] = {
                "baseline": offline.summary(y, a),
                "card": offline.summary(y, b),
                "delta": baseline_summary.paired_delta(
                    [r["qid"] for r in records], y, a, b
                ),
                "corrected": sum(
                    x != t and z == t for t, x, z in zip(y, a, b, strict=True)
                ),
                "broken": sum(
                    x == t and z != t for t, x, z in zip(y, a, b, strict=True)
                ),
            }
    archived = Path(
        "outputs/pa_opsd/history_question_baselines/text/dev_predictions.jsonl"
    )
    previous = {r["sample_id"]: r["predictions"]["both"] for r in rows(archived)}
    if previous != {r["sample_id"]: r["official"] for r in predictions[560:]}:
        raise ValueError("Historical 420-fitted baseline did not reproduce")
    seen = set(texts[:420])
    subset = [r for r, stem in zip(predictions[560:], texts[560:], strict=True) if stem not in seen]
    report["dev_unseen_text"] = {
        arm: offline.summary([r["gold"] for r in subset], [r[arm] for r in subset])
        for arm in matrices
    }
    report["inputs_sha256"][str(archived)] = digest(archived)
    data.write_json(out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
