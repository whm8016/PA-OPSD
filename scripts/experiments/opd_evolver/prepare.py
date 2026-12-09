"""Prepare LongTutor inputs for the pinned upstream executor demo."""

import argparse
import hashlib
import json
import re
from datetime import datetime
from itertools import zip_longest
from pathlib import Path

LABELS = ("Recall Failure", "Conceptual Gap", "Procedural Error", "Transfer Deficit")
BUNDLE = Path("outputs/pa_opsd/fixed_teacher_history_base_20261130_run1/bundle")
FROZEN = Path("outputs/pa_opsd/gold_split_20261120")
HISTORY_PROTOCOL = "official_full_history_v1"
ACTION = (
    'Return one JSON object with the single field "diagnosis". Choose exactly one of: '
    + ", ".join(LABELS)
)


def timestamp(block):
    values = re.findall(r"^时间: (.+)$", block, re.MULTILINE)
    if len(values) != 1:
        raise ValueError("Missing or ambiguous time")
    return datetime.fromisoformat(values[0])


def full_problems():
    manifest = json.loads((FROZEN / "split_manifest.json").read_bytes())
    result = {}
    for filename, split in (("train", "train"), ("prompts", "validation")):
        name = f"development/{filename}.jsonl"
        data = (FROZEN / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["files"][name]:
            raise ValueError(f"Changed official file: {name}")
        ids = []
        for line in data.splitlines():
            sample = json.loads(line)
            msg = sample["messages"][1]
            header = "### INTERACTION HISTORY\n"
            if msg["role"] != "user" or not msg["content"].startswith(header):
                raise ValueError("Unexpected official history prompt")
            history, tail = msg["content"][len(header) :].split(
                "\n\n### CURRENT QUESTION\n"
            )
            current, _ = tail.split("\n\n### MEMORY QUERIES\n")
            key = sample["sample_id"]
            if key in result:
                raise ValueError("Duplicate official sample ID")
            result[key] = "历史作答\n" + history + "\n当前题\n" + current
            ids.append(key)
        if ids != manifest["ids"][split]:
            raise ValueError("Official sample list differs")
    return result


def projected(row, problems):
    problem = problems[row["id"]]
    if (
        problem.split("\n当前题\n")[1].strip()
        != row["public"].split("\n当前题\n")[1].strip()
    ):
        raise ValueError("Current question differs from frozen prompt")
    return {
        "task_id": row["id"],
        "problem": problem,
        "action_space": ACTION,
        "solution": json.dumps({"diagnosis": row["gold"]}),
        "skill_tags": ["student_diagnosis"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    cfg = json.loads((BUNDLE / "protocol.json").read_text(encoding="utf-8"))

    def read(name):
        return [
            json.loads(l)
            for l in (BUNDLE / name).read_text(encoding="utf-8").splitlines()
        ]

    train, dev = read("train.jsonl"), read("dev.jsonl")
    problems = full_problems()
    assert len(train) == 560 and len(dev) == 140

    def keys(r):
        return {(k, str(r[k])) for k in ("uid", "qid", "stem")}

    used = set().union(*(keys(r) for r in dev))
    priority = lambda r: hashlib.sha256(("42|" + r["id"]).encode()).digest()
    ordered = sorted((r for r in train if not r["image"]), key=priority)
    out.mkdir(parents=True, exist_ok=False)
    manifests = {}
    for name, counts in [
        ("source", (2,) * 4),
        ("admission", (4,) * 4),
        ("update", (20, 20, 24, 8)),
    ]:
        chosen = []
        for label, count in zip(LABELS, counts):
            candidates = [
                r for r in ordered if r["gold"] == label and keys(r).isdisjoint(used)
            ]
            if len(candidates) < count:
                raise ValueError(f"{name} {label}: only {len(candidates)}")
            chosen.append(candidates[:count])
        rows = [r for batch in zip_longest(*chosen) for r in batch if r is not None]
        used.update(set().union(*(keys(r) for r in rows)))
        with (out / (name + ".jsonl")).open("x", encoding="utf-8") as f:
            for row in rows:
                print(json.dumps(projected(row, problems), ensure_ascii=False), file=f)
        manifests[name] = [
            {k: r[k] for k in ("id", "uid", "qid", "stem", "gold")} for r in rows
        ]
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "seed": 42,
                "history_protocol": HISTORY_PROTOCOL,
                "files": {
                    f"{k}.jsonl": hashlib.sha256(
                        (out / f"{k}.jsonl").read_bytes()
                    ).hexdigest()
                    for k in manifests
                },
                "upstream": "8e563eda420581043132a69be50241bfe05e881a",
                "bundle_sha256": hashlib.sha256(
                    (BUNDLE / "train.jsonl").read_bytes()
                ).hexdigest(),
                "pools": manifests,
                "source_protocol_seed": cfg.get("seed"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
