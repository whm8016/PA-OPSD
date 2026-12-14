"""Construct a separate real cross-question test on XES training users unseen in the main study."""

import collections
import csv
import json
import random
import re
import sys
from pathlib import Path

from prepare import digest, norm


def read(f):
    return json.loads(f.read_text("utf8"))


root = Path("outputs/pa_opsd/skill_evolution_20261213_r1")


def build(clock=False, spaced=False, compatible=False, fresh=False):
    base = Path("data/xes3g5m/official/XES3G5M")
    bank = base / "metadata/questions.json"
    q = read(bank)
    gold = Path("outputs/pa_opsd/gold_split_20261120")
    skip = {
        j.split("||")[0]
        for v in read(gold / "split_manifest.json")["ids"].values()
        for j in v
    }
    panel = Path("outputs/pa_opsd/bridge_opd_20261213_r3/panel/panel.jsonl")
    blocked = {
        k
        for line in panel.read_text("utf8").splitlines()
        for k in re.findall(r"\[(\d+)\]", json.loads(line)["teacher"][1]["content"])
    }
    for f in ["prompts", "train"]:
        for line in (gold / f"development/{f}.jsonl").read_text("utf8").splitlines():
            blocked.add(
                json.loads(line)["messages"][1]["content"]
                .split("### CURRENT QUESTION\n[")[1]
                .split("]")[0]
            )
    for p in (root / "data03").glob("*.json"):
        if p.name == "manifest.json":
            continue
        for x in read(p):
            skip.add(x["uid"])
            blocked.update([x["k"]] + [d[1] for d in x["d"]])
    if clock:
        for x in read(root / "external01.json"):
            skip.add(x["uid"])
            if not compatible:
                blocked.update([x["k"]] + [d[1] for d in x["history"]])
    bad = {norm(q[k]["content"]) for k in blocked if k in q}
    if fresh:
        for name in ["clock01", "clock02", "clock03", "external01"]:
            skip.update(x["uid"] for x in read(root / (name + ".json")))

    def concept(a):
        leaf = {c.split("----")[-1].strip() for c in a.get("kc_routes", [])}
        if len(leaf) == 1:
            return next(iter(leaf))

    kc = {
        k: concept(v)
        for k, v in q.items()
        if norm(v["content"]) not in bad
        and len(norm(v["content"])) >= 4
        and concept(v)
        and len(v["content"]) <= 160
        and "image_" not in v["content"]
    }
    rng = random.Random(12130635)
    src = base / "question_level/train_valid_sequences_quelevel.csv"
    records = []
    for row in csv.DictReader(src.open(encoding="utf8", newline="")):
        uid = row["uid"]
        if uid in skip:
            continue
        seq = sorted(
            (int(t), k, int(y))
            for k, y, t, a in zip(
                *(
                    row[j].split(",")
                    for j in ["questions", "responses", "timestamps", "selectmasks"]
                ),
                strict=True,
            )
            if a == "1" and k in kc and y in ("0", "1") and int(t) > 0
        )
        for i, (t, k, y) in enumerate(seq):
            if y or i < 6:
                continue
            hist = seq[i - 6 : i]
            if spaced:
                hit = {}
                other = []
                for z in reversed(seq[:i]):
                    if z[0] >= t or z[1] == k:
                        continue
                    if kc[z[1]] == kc[k]:
                        hit.setdefault(z[2], z)
                    elif len(other) < 4:
                        other.append(z)
                if len(hit) != 2 or len(other) != 4:
                    continue
                hist = sorted([*hit.values(), *other])
            if (
                len({a[0] for a in hist} | {t}) != 7
                or len({norm(q[z[1]]["content"]) for z in hist + [(t, k, y)]}) != 7
            ):
                continue
            same = [h for h in hist if kc[h[1]] == kc[k]]
            if clock and (
                len({z[2] for z in same}) != 2
                or len(same) > 4
                or len({z[0] // 1000 for z in hist}) < 6
            ):
                continue
            g = 2 if not same else 1 - same[-1][2]
            if len({a[2] for a in hist}) < 2:
                continue
            records.append((uid, k, t, hist, g))
    rng.shuffle(records)
    print(len(records), collections.Counter(z[-1] for z in records))
    out = []
    count = collections.Counter()
    labels = collections.Counter()
    for uid, k, t, hist, g in records:
        if uid in skip or count[kc[k]] >= (12 if clock else 8) or labels[g] >= 96:
            continue
        skip.add(uid)
        count[kc[k]] += 1
        labels[g] += 1
        rng.shuffle(hist)
        out.append(
            {
                "uid": uid,
                "id": uid + "_kc",
                "k": k,
                "t": t,
                "stem": q[k]["content"],
                "skill": kc[k],
                "history": hist,
                "concepts": [kc[a[1]] for a in hist],
                "g": g,
            }
        )
    print(len(out), len(count), labels)
    return out


if __name__ == "__main__":
    a = build(
        "--clock" in sys.argv,
        "--spaced" in sys.argv,
        "--same-bank" in sys.argv,
        "--fresh" in sys.argv,
    )
    path = root / sys.argv[1]
    with path.open("x", encoding="utf8") as f:
        json.dump(a, f, ensure_ascii=False)
    print(digest(path))
