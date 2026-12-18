"""Offline only. Reconstruct the original panel and the separate 420 expansion."""

import argparse
import csv
import json
import random
import re
from pathlib import Path

from scripts.experiments.diagnoser_evidence.evidence import fields

from .. import bridge_opd as bridge
from ..content_compare import packet_rows

data = bridge.data
ROOT = Path("outputs/pa_opsd")
ORIGINAL = ROOT / "bridge_opd_20261213_r3"
PACKET = ROOT / "router_content_opd_20261212_r2/packet"
SOURCE = ROOT / "gold_evidence_first/inputs_v1"
LINKS = Path("data/pa_opsd/plan_a_links.tsv")
PANEL = "b95c4ed43d49a922f30d9949389e8e589002b2b32ca44a3a5a86a8eb203f831d"
PACKET_SHA = "7858786506e860f5be694d6869faf0b2ec464b9fa362ee29ba54afb860130afd"
SOURCE_SHA = "4b7b40c22d66b22872e5d9be1bf168c4329cf480b29eb4c10f338b96d6178598"
STYLE = (
    "你是一位亲切的小学数学老师。用三句简短的中文，最多100字。不谈诊断和备课。"
    "结合给定的数学切入点，让孩子自己完成计算，最后只提一个具体问题。"
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def vanilla(row):
    system, user = row["public"]
    extra = "\n教师备课（不照抄）\n数学切入点：" + row["private"] + "\n\n" + STYLE
    return [system, dict(user, content=user["content"] + extra)]


def link_map():
    links = {}
    with LINKS.open(encoding="utf8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            for q in row["current"].split():
                for p in row["past"].split():
                    check((q, p) not in links and row["bridge"].strip(), "invalid link")
                    links[q, p] = row["bridge"]
    return links


def candidate(row):
    cur, card = (
        row["public"][1]["content"].removeprefix("当前题\n").split("\n学情记录\n")
    )
    c = fields(cur)
    pool = []
    for h in json.loads(card.split("\n预测诊断：")[0])["可引用历史"]:
        past = fields(h)
        check(past["date"] < c["date"], "history time")
        if past["qid"] != c["qid"] and past["result"] == "正确":
            pool.append(
                (
                    len(set(c["concepts"]) & set(past["concepts"])),
                    past["date"],
                    past["qid"],
                )
            )
    return c["qid"], max(pool)[2] if pool else None


def prepare(out):
    import numpy as np

    from ..classifier_content import features, unpack

    pinned = {
        ORIGINAL / "panel/panel.jsonl": PANEL,
        PACKET / "manifest.json": PACKET_SHA,
        SOURCE / "manifest.json": SOURCE_SHA,
        PACKET / "train.jsonl": bridge.TRAIN,
        PACKET / "dev.jsonl": bridge.DEV,
        PACKET / "folds.json": data.read_json(PACKET / "manifest.json")["folds"],
    }
    for path, sha in pinned.items():
        check(data.digest(path) == sha, str(path))
    data.verify(SOURCE)
    train = packet_rows(PACKET, "train")
    dev = packet_rows(PACKET, "dev")
    src = [
        r
        for name in ("sft_memory_first.jsonl", "stage2.jsonl", data.DEV_PROMPTS)
        for r in data.read_jsonl(SOURCE / name)
    ]
    folds = data.read_json(PACKET / "folds.json")
    check(folds["ids"] == [r["id"] for r in train[:420]], "fold IDs")
    held = []
    for fold in folds["folds"]:
        a, b = fold["fit"], fold["held"]
        check(
            sorted(a + b) == list(range(420))
            and not any(
                data.overlaps([src[i] for i in a], [src[i] for i in b]).values()
            ),
            "fold overlap",
        )
        held.extend(b)
    check(sorted(held) == list(range(420)), "OOF")
    tied = set()
    for i, (row, raw) in enumerate(zip(train + dev, src, strict=True)):
        check(row["id"] == raw["sample_id"], "order")
        cur, hist = unpack(raw)
        if any(fields(h)["date"] == fields(cur)["date"] for h in hist):
            tied.add(i)
        _, card, _ = features(cur, hist, (np.zeros(0), np.zeros(0)))
        check(
            bridge.op.messages(cur, dict(row, card=card)) == row["public"],
            "card changed",
        )
        candidate(row)
        if i >= 560:
            check(set(row) == {"id", "prediction", "public"}, "private dev")
    original = data.read_jsonl(ORIGINAL / "panel/panel.jsonl")
    by_index = {r["index"]: r for r in original}
    check(
        len(by_index) == len(original) == 128 and sum(i < 420 for i in by_index) == 96,
        "panel",
    )
    small, labels, van, epi, reward = [], [], [], [], []
    conflicts, hidden = [], []
    for old in original:
        i = old["index"]
        r = train[i]
        key = r["id"]
        check(
            old["public"] == r["public"]
            and old["id"] == key
            and STYLE in old["teacher"][1]["content"],
            "old inputs",
        )
        ref = data.assistant_target(src[i])
        check(ref["content"].strip() and "<|" not in ref["content"], "target")
        if r["prediction"] != ref["diagnosis"]:
            conflicts.append(key)
        if any(
            f"[{q}]" not in r["public"][1]["content"]
            for q in re.findall(r"\[(\d+)\]", ref["content"])
        ):
            hidden.append(key)
        small.append({k: r[k] for k in ("id", "public", "prediction")})
        labels.append({"id": key, "content": ref["content"]})
        van.append({"id": key, "teacher": vanilla(r)})
        epi.append({"id": key, "teacher": old["teacher"]})
        reward.append({"id": key, "math_step": r["private"]})
    links = link_map()
    expanded = []
    reviews = []
    for i, r in enumerate(train[:420]):
        q, p = candidate(r)
        if i in by_index:
            old = by_index[i]
            teacher, target = old["teacher"], old["target"]
            note = "原128条原文"
        else:
            note = links.get((q, p), "-")
            teacher, target = bridge.view(
                r, reviewed={"qid": q, "past": p, "bridge": note}
            )
        expanded.append(
            {
                "id": r["id"],
                "public": r["public"],
                "prediction": r["prediction"],
                "teacher": teacher,
            }
        )
        reviews.append(
            {
                "index": i,
                "id": r["id"],
                "qid": q,
                "candidate": p,
                "target": target,
                "note": note,
            }
        )
    random.Random(42).shuffle(expanded)

    def stats(indices):
        items = [src[i] for i in indices]
        meta = [data.group_metadata(r) for r in items]
        return {
            "n": len(meta),
            "students": len({m["uid"] for m in meta}),
            "questions": len({m["qid"] for m in meta}),
            "ties": len(set(indices) & tied),
        }

    audit = {
        "panel": stats(list(by_index)),
        "expansion": stats(range(420)),
        "dev": stats(range(560, 700)),
        "overlap_dev": data.overlaps([src[i] for i in by_index], src[560:]),
        "overlap_stage1": 96,
        "overlap_stage2": 32,
        "gold_diagnosis_conflicts": conflicts,
        "gold_mentions_outside_card": hidden,
        "original_cite": sum(bool(r["target"]) for r in original),
        "expansion_cite": sum(bool(r["target"]) for r in reviews),
        "new_cite": sum(
            bool(r["target"]) and r["index"] not in by_index for r in reviews
        ),
        "reused": 96,
        "new": 324,
        "packet": PACKET_SHA,
        "panel_sha": PANEL,
        "sources": {str(k): v for k, v in pinned.items()},
        "links": data.digest(LINKS),
    }
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, rows in {
        "public128": small,
        "sft": labels,
        "vanilla": van,
        "epi": epi,
        "grpo": reward,
        "epi420": expanded,
        "review420": reviews,
        "dev": dev,
    }.items():
        path = out / (name + ".jsonl")
        data.write_rows(path, rows)
        hashes[name] = data.digest(path)
    data.write_json(out / "manifest.json", dict(audit, hashes=hashes))
    print(
        audit["panel"],
        audit["expansion"],
        audit["dev"],
        len(conflicts),
        len(hidden),
        audit["expansion_cite"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out)
