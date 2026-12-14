"""Measure whether a matched first step helps a frozen teacher predict Gold feedback."""

import argparse
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from .content_compare import data, packet_rows


def prepare(packet, source, out):
    data.verify(source)
    gold = {}
    for filename in ("sft_memory_first.jsonl", "stage2.jsonl"):
        for row in data.read_jsonl(source / filename):
            gold[row["sample_id"]] = data.assistant_target(row)["content"]
    train = packet_rows(packet, "train")
    if set(gold) != {r["id"] for r in train}:
        raise ValueError("Teacher probe requires the same 560 Gold training IDs")
    rng = random.Random(42)
    rng.shuffle(train)
    notes, qids, chosen = set(), set(), []
    # Take the smallest class first and reserve different questions and notes.
    counts = Counter(r["prediction"] for r in train)
    for label in sorted(counts, key=lambda c: (counts[c], c)):
        group = []
        for row in train:
            qid = re.search(r"当前题\n\[(\d+)\]", row["public"][1]["content"])[1]
            if (
                row["prediction"] == label
                and qid not in qids
                and row["private"] not in notes
            ):
                qids.add(qid)
                notes.add(row["private"])
                group.append(row)
            if len(group) == 8:
                break
        if len(group) != 8:
            raise ValueError(f"Insufficient distinct questions for {label}")
        for index, row in enumerate(group):
            other = group[(index + 1) % len(group)]
            chosen.append(
                {"id": row["id"], "control_id": other["id"], "gold": gold[row["id"]]}
            )
    if len(chosen) != 32:
        raise ValueError("Expected eight training cases per diagnosis")
    out.mkdir(parents=True, exist_ok=False)
    data.write_rows(out / "cases.jsonl", chosen)
    data.write_json(
        out / "design.json",
        {
            "seed": 42,
            "n": 32,
            "gold_tokens": 48,
            "cases_sha": data.digest(out / "cases.jsonl"),
            "training_sha": data.digest(packet / "train.jsonl"),
            "contrasts": ["matched-public", "matched-shuffled"],
            "design": "Each same-diagnosis group uses the same eight notes as its negative controls. "
            "The teacher sees no Gold feedback. The target is the first up to 48 true feedback tokens.",
        },
    )


def run(packet, plan, model_path, pin, out):
    import torch
    from transformers import AutoTokenizer

    from . import content_opsd as op

    design = data.read_json(plan / "design.json")
    if design["training_sha"] != data.digest(packet / "train.jsonl") or design[
        "cases_sha"
    ] != data.digest(plan / "cases.jsonl"):
        raise ValueError("Probe plan does not match training packet")
    rows = {r["id"]: r for r in packet_rows(packet, "train")}
    cases = data.read_jsonl(plan / "cases.jsonl")
    out.mkdir(parents=True, exist_ok=False)
    revision = op.verified_base(pin, model_path)["base_revision"]
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = op.baseline.new_student(model_path)
    model.eval()
    results = []
    with torch.inference_mode(), model.disable_adapter():
        for case in cases:
            row, control = rows[case["id"]], rows[case["control_id"]]
            if (
                row["prediction"] != control["prediction"]
                or row["private"] == control["private"]
            ):
                raise ValueError("Invalid negative control")
            target = tok.encode(case["gold"], add_special_tokens=False)[
                : design["gold_tokens"]
            ]
            if not target:
                raise ValueError("Empty target")
            views = {
                "public": row["public"],
                "matched": op.teacher_messages(row, "step"),
                "shuffled": op.teacher_messages(
                    dict(row, private=control["private"]), "step"
                ),
            }
            scores = {}
            for name, view in views.items():
                prompt = op.ids(tok, view)
                logits = op.logits(model, prompt, target)
                logp = logits.float().log_softmax(-1)
                scores[name] = logp[range(len(target)), target].mean().item()
            results.append(
                {
                    "id": row["id"],
                    "control": control["id"],
                    "prediction": row["prediction"],
                    "scored_tokens": len(target),
                    "scores": scores,
                }
            )
    data.write_rows(out / "per_item.jsonl", results)
    summary = {
        "base_revision": revision,
        "cases_sha": design["cases_sha"],
        "sample_count": len(results),
        "optimization_steps": 0,
        "external_calls": 0,
        "reference_examples_in_prompt": 0,
    }
    for control in ("public", "shuffled"):
        deltas = [r["scores"]["matched"] - r["scores"][control] for r in results]
        summary["matched_minus_" + control] = {
            "positive": sum(d > 0 for d in deltas),
            "tied": sum(d == 0 for d in deltas),
            "mean": mean(deltas),
        }
    data.write_json(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action, names in [
        ("prepare", ("packet", "source", "out")),
        ("run", ("packet", "plan", "model", "pin", "out")),
    ]:
        sub = subs.add_parser(action)
        for name in names:
            sub.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.packet, args.source, args.out)
    else:
        run(args.packet, args.plan, args.model, args.pin, args.out)
