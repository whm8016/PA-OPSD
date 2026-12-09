"""Freeze student inputs and annotation-selected historical evidence on the fixed split."""

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from . import slow_cycle_data as shared
from .prepare import FROZEN, full_problems, timestamp

ARMS = ("ce", "gold", "gold_evidence")
TRAIN = FROZEN / "development/train.jsonl"
OFFICIAL = shared.OFFICIAL
SPLIT_SHA = "d1497e692514c01ed09a26c69ac555272621f07d3877d0a2f86d11389be6bf5f"
OFFICIAL_SHA = "4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861"
DEFINITIONS = (
    "Recall Failure: Forgot previously mastered knowledge (> 4 days).",
    "Conceptual Gap: Fundamental misunderstanding of the concept (New or complex topic).",
    "Procedural Error: Understands concept but fails in calculation/steps (Complex problem or careless mistake).",
    "Transfer Deficit: Fails to apply knowledge in a novel context or variation.",
)


def checked(path, sha):
    if shared.digest(path) != sha:
        raise ValueError(f"Source hash mismatch: {path}")


def cited_facts(problem, reason):
    _, current, blocks = shared.history_parts(problem)
    current_id = current.splitlines()[0]
    cited = set(re.findall(r"\[\d+\]", reason)) - {current_id}
    for first, last in re.findall(r"\[(\d+)\]\s*[-–—至到~]\s*\[(\d+)\]", reason):
        if 0 < int(last) - int(first) <= 10:
            cited.update(f"[{qid}]" for qid in range(int(first) + 1, int(last)))
    cited.discard(current_id)
    # Preserve every strictly prior attempt at a referenced ID, in source order.
    return [
        b
        for b in blocks
        if b.splitlines()[0] in cited and timestamp(b) < timestamp(current)
    ]


def prompt(row, view):
    messages = [
        {"role": "system", "content": shared.SYSTEM},
        {"role": "user", "content": row["problem"] + "\n" + "\n".join(DEFINITIONS)},
    ]
    if view in ("public", "ce"):
        return messages
    if view not in ("gold", "gold_evidence"):
        raise ValueError(view)
    extra = "\n训练参考诊断：" + row["gold"]
    if view == "gold_evidence" and row["facts"]:
        extra += "\n标注理由引用并经历史核对的记录：\n" + "\n\n".join(row["facts"])
    messages[-1]["content"] += extra
    return messages


def tokens(tok, row, view, unused):
    rendered = tok.apply_chat_template(
        prompt(row, view), tokenize=False, add_generation_prompt=True
    )
    return tok.encode(rendered + "历史证据题号：", add_special_tokens=False)


def freeze(out, tokenizer):
    from transformers import AutoTokenizer

    checked(FROZEN / "split_manifest.json", SPLIT_SHA)
    checked(OFFICIAL / "manifest.json", OFFICIAL_SHA)
    checked(shared.PRIOR / "plan.json", shared.PLAN_SHA)
    base = shared.read(shared.PRIOR / "plan.json")["base_hashes"]
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        checked(tokenizer / name, base[name])
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    problems = full_problems()
    split = shared.read(FROZEN / "split_manifest.json")
    if any(split["split_overlap"].values()):
        raise ValueError("Overlapping fixed split")
    out.mkdir(parents=True, exist_ok=False)
    train = []
    for sample in shared.rows(TRAIN):
        key = sample["sample_id"]
        target = sample["messages"][-1]
        if target["role"] != "assistant" or sample["split"] != "train":
            raise ValueError(key)
        gold = json.loads(target["content"])
        if gold["diagnosis"] not in shared.LABELS or not gold["reason"].strip():
            raise ValueError(key)
        train.append(
            {
                "id": key,
                "problem": problems[key],
                "gold": gold["diagnosis"],
                "facts": cited_facts(problems[key], gold["reason"]),
            }
        )
    random.Random(shared.SEED).shuffle(train)
    official = out / "official"
    (official / "upstream").mkdir(parents=True)
    ref = shared.read(OFFICIAL / "manifest.json")
    for name, sha in ref["files"].items():
        if name.startswith("upstream/") or name in ("inputs.jsonl", "gold.jsonl"):
            checked(OFFICIAL / name, sha)
            if name.startswith("upstream/"):
                shutil.copyfile(OFFICIAL / name, official / name)
    inputs = shared.rows(OFFICIAL / "inputs.jsonl")
    annotations = {r["_key"]: r for r in shared.rows(OFFICIAL / "gold.jsonl")}
    dev, queries = [], []
    for sample in inputs:
        key = sample["_key"]
        problem = (
            "历史作答\n"
            + "\n\n".join(sample["history_info"])
            + "\n当前题\n"
            + sample["question_info"]
        )
        if problems[key] != problem or len(sample["history_info"]) != 199:
            raise ValueError(key)
        target = annotations[key]
        qs = [{"query": v["query"]} for v in target["memory"]]
        if len(qs) != 3 or target["diagnosis"] not in shared.LABELS:
            raise ValueError(key)
        queries.append({"_key": key, "memory": qs})
        dev.append({"id": key, "problem": problem, "gold": target["diagnosis"]})
    for group, records, count in (("train", train, 560), ("validation", dev, 140)):
        ids = {r["id"] for r in records}
        if (
            len(records) != len(ids)
            or len(ids) != count
            or ids != set(split["ids"][group])
        ):
            raise ValueError(group)
    shared.write_rows(official / "inputs.jsonl", inputs)
    shared.write_rows(official / "queries.jsonl", queries)
    shared.save(official / "prompt_hashes.json", ref["prompt_sha256"])
    sys.path.insert(0, str((OFFICIAL / "upstream").resolve()))
    import eval_ai_tutor as evaluator
    from gpt_memory_diagnose import DIAGNOSTIC_SCHEMA

    if (
        tuple(f"{label}: {DIAGNOSTIC_SCHEMA[label]['desc']}" for label in shared.LABELS)
        != DEFINITIONS
    ):
        raise ValueError("Definition differs from official revision")
    official_lengths = {}
    for sample, query in zip(inputs, queries, strict=True):
        key = evaluator._sample_key(sample)
        pair = evaluator._build_prompts(sample, query)
        if (
            hashlib.sha256(json.dumps(pair, ensure_ascii=False).encode()).hexdigest()
            != ref["prompt_sha256"][key]
        ):
            raise ValueError("Official prompt changed; launch with PYTHONHASHSEED=0")
        rendered = tok.apply_chat_template(
            evaluator.build_messages(*pair), tokenize=False, add_generation_prompt=True
        )
        length = len(tok.encode(rendered, add_special_tokens=False))
        if length + 3000 > 32768:
            raise ValueError(f"Official generation exceeds context: {key}")
        official_lengths[key] = length
    shared.write_rows(out / "update.jsonl", train)
    shared.write_rows(out / "dev.jsonl", dev)
    audit = []
    for r in train + dev:
        views = ("public", "gold", "gold_evidence") if "facts" in r else ("public",)
        lengths = {v: len(tokens(tok, r, v, None)) for v in views}
        if (
            max(lengths.values())
            + shared.EVIDENCE_TOKENS
            + len(tok.encode(shared.SUFFIX))
            + 1
            > 32768
        ):
            raise ValueError(f"Context overflow: {r['id']}")
        audit.append(
            {
                "id": r["id"],
                "lengths": lengths,
                "official_tokens": official_lengths.get(r["id"]),
            }
        )
    shared.write_rows(out / "token_lengths.jsonl", audit)
    shared.save(
        out / "base_verification.json",
        {"base_revision": ref["base_revision"], "verified": base},
    )
    shared.save(
        out / "manifest.json",
        {
            "experiment": "diagnosis_privilege_v1",
            "seed": shared.SEED,
            "arms": ARMS,
            "split_sha256": SPLIT_SHA,
            "official_sha256": OFFICIAL_SHA,
            "upstream": ref["upstream_commit"],
            "train": dict(Counter(r["gold"] for r in train)),
            "dev": dict(Counter(r["gold"] for r in dev)),
            "with_evidence": dict(Counter(r["gold"] for r in train if r["facts"])),
            "max_training_prompt": max(
                max(a["lengths"].values()) for a in audit[: len(train)]
            ),
            "files": {
                p.relative_to(out).as_posix(): shared.digest(p)
                for p in out.rglob("*")
                if p.is_file()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    args = parser.parse_args()
    freeze(args.out, args.tokenizer)
