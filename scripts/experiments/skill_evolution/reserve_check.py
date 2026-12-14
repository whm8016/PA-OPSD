"""Validate reserved records against original events without scoring model outputs."""

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from aggregate import read, root
from prepare import digest, norm


def audit(folder):
    manifest = read(folder / "manifest.json")
    assert all(digest(Path(k)) == v for k, v in manifest["files"].items())
    old_users = set()
    old_questions = set()
    for name in manifest["files"]:
        path = Path(name)
        if path.parent.name == "data03" or path.parent == root:
            for x in read(path):
                old_users.add(x["uid"])
                old_questions.add(x["k"])
                old_questions.update(a[1] for a in x.get("d", x.get("history")))
    gold = root.parent / "gold_split_20261120"
    old_users.update(
        a.split("||")[0]
        for g in read(gold / "split_manifest.json")["ids"].values()
        for a in g
    )
    all_history = set()
    for name in ("train", "prompts"):
        for row in (
            (gold / "development" / (name + ".jsonl")).read_text("utf8").splitlines()
        ):
            h, c = json.loads(row)["messages"][1]["content"].split(
                "### CURRENT QUESTION\n"
            )
            old_questions.add(re.search(r"\[(\d+)\]", c)[1])
            all_history.update(re.findall(r"^\[(\d+)\]", h, re.MULTILINE))
    for line in (
        (root.parent / "bridge_opd_20261213_r3/panel/panel.jsonl")
        .read_text("utf8")
        .splitlines()
    ):
        row = json.loads(line)
        for key in ("public", "teacher"):
            old_questions.update(re.findall(r"\[(\d+)\]", row[key][1]["content"]))
    base = Path("data/xes3g5m/official/XES3G5M")
    bank = read(base / "metadata/questions.json")

    def stem(k):
        return norm(bank[k]["content"])

    old_stems = {stem(k) for k in old_questions if k in bank}
    users = set()
    topics = set()
    sets = {}
    for tag, n in [("cal", 192), ("confirm", 576)]:
        f = folder / (tag + ".json")
        assert digest(f) == manifest["pools"][tag]["sha"]
        xs = read(f)
        assert len(xs) == n and Counter(x["g"] for x in xs) == {
            i: n // 3 for i in range(3)
        }
        ids = {x["uid"] for x in xs}
        assert len(ids) == n and not (users | old_users) & ids
        users.update(ids)
        pool_topics = set()
        keys = set()
        wanted = defaultdict(set)
        images = 0
        for x in xs:
            h = x["history"]
            assert (
                len(h) == 6
                and len({z[0] // 1000 for z in h}) == 6
                and max(z[0] for z in h) // 1000 < x["t"] // 1000
            )
            assert len({stem(z[1]) for z in h} | {stem(x["k"])}) == 7
            assert bank[x["k"]]["content"] == x["stem"] and "image_" not in x["stem"]
            images += sum("image_" in bank[z[1]]["content"] for z in h)
            for z, c in zip(
                [*h, [x["t"], x["k"], 0]], [*x["concepts"], x["skill"]], strict=True
            ):
                assert {
                    r.split("----")[-1].strip() for r in bank[z[1]]["kc_routes"]
                } == {c}
                pool_topics.add(c)
                keys.add(z[1])
                wanted[x["uid"]].add(tuple(z))
            matches = sorted(
                (a[0], a[2])
                for a, c in zip(h, x["concepts"], strict=True)
                if c == x["skill"]
            )
            assert x["g"] == (2 if not matches else int(matches[-1][1] == 0))
        assert not keys & old_questions and not {stem(k) for k in keys} & old_stems
        old_stems.update(stem(k) for k in keys)
        assert not pool_topics & topics
        topics.update(pool_topics)
        with (base / "question_level/train_valid_sequences_quelevel.csv").open(
            encoding="utf8", newline=""
        ) as f:
            for row in csv.DictReader(f):
                if row["uid"] not in wanted:
                    continue
                for t, k, y, m in zip(
                    *(
                        row[a].split(",")
                        for a in ("timestamps", "questions", "responses", "selectmasks")
                    ),
                    strict=True,
                ):
                    if m == "1":
                        wanted[row["uid"]].discard((int(t), k, int(y)))
        assert not any(wanted.values())
        sets[tag] = {
            "students": len(ids),
            "events": 7 * n,
            "questions": len(keys),
            "all_topics": len(pool_topics),
            "targets": len({x["skill"] for x in xs}),
            "prior_image_items": images,
            "shared_with_open_gold_historical_ids": len(all_history & keys),
            "correct_counts": [sum(x["g"] == k for x in xs) for k in range(3)],
        }
    with (folder / "checked.json").open("x", encoding="utf8") as f:
        json.dump(sets, f, indent=2)
    print(sets)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
