"""Prepare paired full-history diagnosis inputs for a frozen-teacher slow-cycle pilot."""

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

from . import attribution
from .prepare import BUNDLE, LABELS, full_problems, timestamp

ROOT = Path("outputs/pa_opsd")
PRIOR = ROOT / "opdevolver_dev86_20261208_r2"
OFFICIAL = (
    ROOT / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
)
SEED = 42
EVIDENCE_TOKENS = 8
SUFFIX = '\n{"diagnosis":"'
TARGET = ",".join(LABELS)
SYSTEM = (
    "你负责诊断当前错题。先写一个支持判断的、严格早于当前题的历史题号；"
    "没有证据写 NONE。接下来填写英文诊断，四种取值为 " + TARGET + "。"
)
RULE_FILE_SHA = "dc6a956b3fa799114305faa4c0bebc600d7a107a9f9fa9d6b1c9e2fffae1c276"
PLAN_SHA = "70a6dc7d95a25d5f1d2270e59f94c7d7444522cbb09faf68b1842fb9c0837528"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]


def save(p, v):
    p.write_text(
        json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def write_rows(p, values):
    with p.open("x", encoding="utf8") as f:
        for v in values:
            print(json.dumps(v, ensure_ascii=False, allow_nan=False), file=f)


def history_parts(problem):
    h, now = re.split(r"\n当前题\n(?=\[\d+\]\n)", problem.removeprefix("历史作答\n"))
    blocks = re.split(r"\n+(?=\[\d+\]\n)", h)
    if len(blocks) != 199 or any(timestamp(b) > timestamp(now) for b in blocks):
        raise ValueError("Incomplete or future history")
    return h, now, blocks


def citation_status(problem, text):
    text = text.strip()
    if text.upper() == "NONE":
        return "abstained"
    if not re.fullmatch(r"(?:\d+|\[\d+\])", text):
        return "invalid_format"
    qid = text.strip("[]")
    _, current, blocks = history_parts(problem)
    matches = [timestamp(b) for b in blocks if b.splitlines()[0] == "[" + qid + "]"]
    if not matches:
        return "unknown_qid"
    if any(t < timestamp(current) for t in matches):
        return "strict_prior_qid"
    return "same_time_only"


def evidence(problem):
    _, now, blocks = history_parts(problem)

    def leaf(block):
        tags = re.search(r"^知识点: (.+)$", block, re.MULTILINE)[1]
        return re.split("[,，]", tags)[-1].strip()

    tag = leaf(now)
    hits = [b for b in blocks if timestamp(b) < timestamp(now) and leaf(b) == tag]
    if not hits:
        return f"当前末级标签 {tag}。严格在先的同末级标签记录为 0 条。"
    last = max(map(timestamp, hits))
    recent = [b for b in hits if timestamp(b) == last]
    entries = [
        (b.splitlines()[0], re.search(r"^结果: (正确|错误)$", b, re.MULTILINE)[1])
        for b in recent
    ]
    days = (timestamp(now) - last).total_seconds() / 86400
    return f"当前末级标签 {tag}。同标签记录 {len(hits)} 条，最近同时刻距今 {days:.6f} 天，题号及结果 {entries}。"


def prompt(row, view, rule):
    user = row["problem"] + "\n" + attribution.DEFINITIONS
    if view != "public":
        if view not in ("blind", "blind_rule", "gold", "gold_rule"):
            raise ValueError(view)
        user += "\n教师核对的历史事实：" + row["card"]
        if view.startswith("gold"):
            user += "\n训练参考诊断：" + row["gold"]
        if view.endswith("_rule"):
            user += "\n候选诊断经验：" + rule
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def tokens(tok, row, view, rule):
    rendered = tok.apply_chat_template(
        prompt(row, view, rule), tokenize=False, add_generation_prompt=True
    )
    return tok.encode(rendered + "历史证据题号：", add_special_tokens=False)


def identity(r, problem):
    history = problem.split("\n当前题\n")[0]
    return attribution.keys(r) | {
        ("history", hashlib.sha256(history.encode()).hexdigest())
    }


def freeze(out, tokenizer):
    from transformers import AutoTokenizer

    plan_path = PRIOR / "plan.json"
    rules = PRIOR / "bupt/pairs_24.json"
    if digest(rules) != RULE_FILE_SHA or digest(plan_path) != PLAN_SHA:
        raise ValueError("Wrong archived induction")
    plan = read(plan_path)
    rule = read(rules)["value"]
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if digest(tokenizer / name) != plan["base_hashes"][name]:
            raise ValueError(name)
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    train, dev = [rows(BUNDLE / (name + ".jsonl")) for name in ("train", "dev")]
    expected = [
        "5c5fb646d2cd052707449a54c86982538121cb8d1f80ca42eee795243a3cf3e9",
        "f60ca118098c893ff4ebbecdd9c4ab1dd5c41cf1ad7415422875b91851cd398b",
    ]
    if [digest(BUNDLE / f) for f in ("train.jsonl", "dev.jsonl")] != expected:
        raise ValueError("Wrong source archive")
    problems = full_problems()
    keys = {r["id"]: identity(r, problems[r["id"]]) for r in train + dev}
    source_ids = [r["id"] for r in plan["sources"]]
    used = set().union(*(keys[k] for k in source_ids + [r["id"] for r in dev]))
    available = [r for r in train if not r["image"] and used.isdisjoint(keys[r["id"]])]
    random.Random(SEED).shuffle(available)
    gate = []
    for label in (LABELS[3], LABELS[0], LABELS[1], LABELS[2]):
        count = 0
        for r in available:
            if r["gold"] == label and used.isdisjoint(keys[r["id"]]):
                gate.append(r)
                used.update(keys[r["id"]])
                count += 1
                if count == 6:
                    break
        if count != 6:
            raise ValueError("Gate missing required class support")
    train_rows = [r for r in available if used.isdisjoint(keys[r["id"]])]
    panel = {r["id"]: r for r in plan["panel"]}
    dev_rows = [r for r in dev if r["id"] in panel]
    if len(dev_rows) != 86 or any(
        problems[r["id"]] != panel[r["id"]]["problem"]
        or r["gold"] != panel[r["id"]]["gold"]
        for r in dev_rows
    ):
        raise ValueError("Panel changed")
    if set(Counter(r["gold"] for r in train_rows)) != set(LABELS):
        raise ValueError("Missing update class")
    out.mkdir(parents=True, exist_ok=False)
    counts = {}
    audit = []
    for split, data in (("gate", gate), ("update", train_rows), ("dev", dev_rows)):
        result = []
        for r in data:
            item = {k: r[k] for k in ("id", "qid", "gold")}
            item["problem"] = problems[r["id"]]
            item["card"] = evidence(item["problem"])
            lens = {
                v: len(tokens(tok, item, v, rule))
                for v in (
                    ("public",)
                    if split == "dev"
                    else ("public", "blind", "blind_rule", "gold", "gold_rule")
                )
            }
            if (
                max(lens.values())
                + EVIDENCE_TOKENS
                + len(tok.encode(SUFFIX, add_special_tokens=False))
                + 1
                > 32768
            ):
                raise ValueError("Prompt exceeds model window")
            audit.append(
                {"id": r["id"], "split": split, "lengths": lens, "history_count": 199}
            )
            result.append(item)
        write_rows(out / (split + ".jsonl"), result)
        counts[split] = dict(Counter(r["gold"] for r in data))
    manifest = read(OFFICIAL / "manifest.json")
    if manifest["upstream_commit"] != "ba40af3b9e976f5960c42a15a645c0e9c3a7d718":
        raise ValueError("Official revision")
    official = out / "official"
    (official / "upstream").mkdir(parents=True)
    files = manifest["files"]
    for name, sha in files.items():
        if name.startswith("upstream/"):
            if digest(OFFICIAL / name) != sha:
                raise ValueError(name)
            shutil.copyfile(OFFICIAL / name, official / name)
    for name in ("inputs.jsonl", "gold.jsonl"):
        if digest(OFFICIAL / name) != files[name]:
            raise ValueError(name)
    original = {r["_key"]: r for r in rows(OFFICIAL / "inputs.jsonl")}
    gold = {r["_key"]: r for r in rows(OFFICIAL / "gold.jsonl")}
    queries = []
    inputs = []
    for r in dev_rows:
        k = r["id"]
        obj = original[k]
        if (
            "历史作答\n"
            + "\n\n".join(obj["history_info"])
            + "\n当前题\n"
            + obj["question_info"]
            != problems[k]
            or gold[k]["diagnosis"] != r["gold"]
        ):
            raise ValueError("Official input differs")
        query = [{"query": v["query"]} for v in gold[k]["memory"]]
        if len(query) != 3:
            raise ValueError(k)
        queries.append({"_key": k, "memory": query})
        inputs.append(obj)
    save(
        official / "prompt_hashes.json",
        {r["id"]: manifest["prompt_sha256"][r["id"]] for r in dev_rows},
    )
    write_rows(official / "queries.jsonl", queries)
    write_rows(official / "inputs.jsonl", inputs)
    write_rows(out / "token_lengths.jsonl", audit)
    save(
        out / "base_verification.json",
        {
            "base_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
            "verified": plan["base_hashes"],
        },
    )
    save(
        out / "manifest.json",
        {
            "rule": rule,
            "source_ids": source_ids,
            "source_sha": PLAN_SHA,
            "rule_sha": RULE_FILE_SHA,
            "seed": SEED,
            "counts": counts,
            "available": len(available),
            "label_order": LABELS,
            "history": "199 records in original order; teacher evidence strictly earlier",
            "gate": "blind Macro-F1 improves, correct count and procedural recall do not decrease, recall hits increase, gold-conditioned mean gold NLL decreases",
            "files": {
                p.relative_to(out).as_posix(): digest(p)
                for p in out.rglob("*")
                if p.is_file()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.out, args.tokenizer)
