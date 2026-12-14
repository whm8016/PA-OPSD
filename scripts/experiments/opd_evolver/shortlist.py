"""Replay a frozen Qwen top-two prefix shortlist alongside the two experience answers."""

import argparse
import math
from pathlib import Path

from scripts.experiments.opd_evolver.residual import (
    LABELS,
    PANEL,
    ROOT,
    baseline_summary,
    choose_qwen,
    data,
    offline,
)


def replay(run, out):
    out.mkdir(parents=True, exist_ok=False)
    prefix_root = ROOT / "official_diagnosis_420/run_13867_r2"
    file = prefix_root / "runs/fixed_prefix/fixed_prefix.jsonl"
    expected = data.read_json(prefix_root / "fixed_paired.json")["sources"]
    if [data.digest(file)] != list(expected.values()):
        raise ValueError("Prefix source does not match its verified archive")
    locked = data.read_jsonl(run / "dev560fit_lock.jsonl")
    ids = [r["sample_id"] for r in locked]
    prefix = data.read_jsonl(file)
    lookup = {r["_key"]: r for r in prefix}
    originals = data.read_jsonl(PANEL)
    panel = {r["id"]: r for r in originals}
    if not (
        len(ids) == len(set(ids)) == len(prefix) == len(lookup) == 140
        and set(ids) == set(lookup)
        and len(originals) == len(panel) == 86
        and panel.keys() <= set(ids)
    ):
        raise ValueError("Different panel or fixed-prefix inputs")
    selected = data.read_json(run / "selection.json")["best"][0] + "_560"
    predictions = []
    for case in locked:
        key = case["sample_id"]
        r = lookup[key]
        logits = r["base_scores"]
        if set(logits) != set(LABELS) or not all(map(math.isfinite, logits.values())):
            raise ValueError("Invalid four-way generator scores")
        ranked = sorted(logits, key=logits.get, reverse=True)
        if ranked[0] != r["base"]:
            raise ValueError("Ranking differs from stored Qwen label")
        scores = case["scores"][selected]
        if len(scores) != len(LABELS) or not all(map(math.isfinite, scores)):
            raise ValueError("Invalid selector scores")
        arms = {"prefix_only": ranked[:2]}
        if key in panel:
            defs, exp = panel[key]["definitions_only"], panel[key]["bupt_24"]
            arms.update(
                {
                    "two_answers": [defs, exp],
                    "prefix_and_definition": [defs, *ranked[:2]],
                    "prefix_and_both": [defs, exp, *ranked[:2]],
                }
            )
        # This additional label is an explicit classifier override, shared by both arms.
        transfer = (
            ["Transfer Deficit"]
            if choose_qwen(scores, LABELS) == "Transfer Deficit"
            else []
        )
        arms["prefix_transfer"] = [*arms["prefix_only"], *transfer]
        if key in panel:
            arms["definition_transfer"] = [*arms["prefix_and_definition"], *transfer]
            arms["experience_transfer"] = [*arms["prefix_and_both"], *transfer]
        predictions.append(
            {
                "sample_id": key,
                "blank_prefix": r["blank_prefix"],
                "qwen_top2": ranked[:2],
                "transfer_override": bool(transfer),
                "candidates": arms,
                "answers": {a: choose_qwen(scores, v) for a, v in arms.items()},
            }
        )
    data.write_rows(out / "locked.jsonl", predictions)
    goldrows = data.read_jsonl(run / "dev140.jsonl")
    refs = {r["sample_id"]: r for r in goldrows}
    assert len(goldrows) == len(refs) == 140 and set(refs) == set(ids)
    report = {}
    for split, records in (
        ("panel86", [r for r in predictions if r["sample_id"] in panel]),
        ("dev140", predictions),
    ):
        gold = [refs[r["sample_id"]]["gold"] for r in records]
        arms = (
            list(records[0]["answers"])
            if split == "panel86"
            else ["prefix_only", "prefix_transfer"]
        )
        report[split] = {}
        for arm in arms:
            guesses = [r["answers"][arm] for r in records]
            stat = offline.summary(gold, guesses)
            for label, group in stat["classes"].items():
                group["recall"] = group["correct"] / group["support"]
                group["covered"] = sum(
                    y == label and y in r["candidates"][arm]
                    for y, r in zip(gold, records, strict=True)
                )
            stat["candidate_ceiling_correct"] = sum(
                y in r["candidates"][arm] for y, r in zip(gold, records, strict=True)
            )
            report[split][arm] = stat
        if split == "panel86":
            for arm in ("two_answers", "prefix_and_definition"):
                report[split][arm + "_delta"] = baseline_summary.paired_delta(
                    [refs[r["sample_id"]]["qid"] for r in records],
                    gold,
                    [r["answers"][arm] for r in records],
                    [r["answers"]["prefix_and_both"] for r in records],
                )
            for arm in ("definition_transfer", "prefix_and_both"):
                report[split][arm + "_to_experience_transfer"] = (
                    baseline_summary.paired_delta(
                        [refs[r["sample_id"]]["qid"] for r in records],
                        gold,
                        [r["answers"][arm] for r in records],
                        [r["answers"]["experience_transfer"] for r in records],
                    )
                )
        data.write_rows(
            out / (split + ".jsonl"),
            [dict(**r, gold=g) for r, g in zip(records, gold, strict=True)],
        )
    data.write_json(out / "summary.json", report)
    data.write_json(
        out / "status.json",
        {
            "status": "complete",
            "seed": 42,
            "k": 2,
            "selector": selected,
            "class_order": LABELS.tolist(),
            "blank_prefix": sum(bool(r["blank_prefix"]) for r in predictions),
            "gpu": 0,
            "judge_calls": 0,
            "sources": {
                str(p): data.digest(p)
                for p in [
                    file,
                    PANEL,
                    run / "dev560fit_lock.jsonl",
                    run / "selection.json",
                    Path(__file__),
                ]
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.run, args.out)
