"""Inventory only. No model selection or evaluation using these pools."""

import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from prepare import digest, norm


def inventory(
    out,
    all_history=False,
    longitudinal=False,
    by_concept=False,
    retrieve=False,
    metadata_history=False,
):
    out.mkdir(exist_ok=False, parents=True)
    files = {}

    def load(f):
        files[str(f)] = digest(f)
        return json.loads(f.read_text("utf8"))

    base = Path("data/xes3g5m/official/XES3G5M")
    p = Path("outputs/pa_opsd")
    old = p / "skill_evolution_20261213_r1"
    gold = p / "gold_split_20261120"
    q = load(base / "metadata/questions.json")
    users = {
        k.split("||")[0]
        for v in load(gold / "split_manifest.json")["ids"].values()
        for k in v
    }
    blocked = set()
    for f in [
        gold / "development/train.jsonl",
        gold / "development/prompts.jsonl",
        p / "bridge_opd_20261213_r3/panel/panel.jsonl",
    ]:
        files[str(f)] = digest(f)
        for line in f.read_text("utf8").splitlines():
            x = json.loads(line)
            if "messages" in x:
                msg = x["messages"][1]["content"]
                if not all_history:
                    msg = msg.split("### CURRENT QUESTION\n")[1].split("### MEMORY")[0]
            else:
                msg = x["public"][1]["content"] + "\n" + x["teacher"][1]["content"]
            blocked.update(re.findall(r"\[(\d+)\]", msg))
    for f in sorted((old / "data03").glob("*.json")) + [
        old / (tag + ".json")
        for tag in ["external01", "fresh01", "clock01", "clock02", "clock03"]
    ]:
        if f.name == "manifest.json":
            continue
        for x in load(f):
            users.add(x["uid"])
            blocked.add(x["k"])
            blocked.update(z[1] for z in x.get("history", x.get("d")))
    stems = {k: norm(v["content"]) for k, v in q.items()}
    ban = {stems[k] for k in blocked if k in q}
    kc = {}
    for k, v in q.items():
        leaves = {z.split("----")[-1].strip() for z in v.get("kc_routes", [])}
        if (
            len(leaves) == 1
            and "" not in leaves
            and stems[k] not in ban
            and len(stems[k]) >= 4
            and (
                metadata_history
                or ("image_" not in v["content"] and len(v["content"]) <= 160)
            )
        ):
            kc[k] = leaves.pop()
    seed = 121316
    rng = random.Random(seed)
    bank = sorted({stems[k] for k in kc})
    rng.shuffle(bank)
    cal = set(bank[: len(bank) * 2 // 5])
    fold = {k: int(stems[k] not in cal) for k in kc}
    if by_concept:
        owners = {}
        for k, topic in kc.items():
            owners.setdefault(stems[k], set()).add(topic)
        kc = {k: v for k, v in kc.items() if len(owners[stems[k]]) == 1}
        topics = sorted(set(kc.values()))
        rng.shuffle(topics)
        cal = set(topics[: len(topics) * (3 if retrieve else 4) // 10])
        fold = {k: int(v not in cal) for k, v in kc.items()}
    src = base / "question_level/train_valid_sequences_quelevel.csv"
    files[str(src)] = digest(src)
    candidates = [[], []]
    segments = []
    by_user = {}
    # Keep only attempts from a single bank. Never resolve tied events by file order.
    with src.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            uid = row["uid"]
            if uid in users:
                continue
            seq = by_user.setdefault(uid, [[], []]) if longitudinal else [[], []]
            for k, y, t, m in zip(
                *(
                    row[j].split(",")
                    for j in ("questions", "responses", "timestamps", "selectmasks")
                ),
                strict=True,
            ):
                if m == "1" and k in kc and y in ("0", "1") and int(t) > 0:
                    seq[fold[k]].append((int(t), k, int(y)))
            if not longitudinal:
                segments.append((uid, seq))
    for uid, seq in by_user.items() if longitudinal else segments:
        for i, a in enumerate(seq):
            a.sort()
            for j in range(6, len(a)):
                t, k, y = a[j]
                if y or "image_" in q[k]["content"] or len(q[k]["content"]) > 160:
                    continue
                window = a[j - 6 : j + 1]
                if longitudinal:
                    # Select the last six distinct items. Skip ambiguous seconds entirely.
                    past = [
                        z
                        for z in a[:j]
                        if z[0] // 1000 < t // 1000 and stems[z[1]] != stems[k]
                    ]
                    cnt = Counter((z[0] // 1000, kc[z[1]]) for z in past)
                    keep = {}
                    ranked = list(reversed(past))
                    if retrieve:
                        ranked.sort(key=lambda z: kc[z[1]] != kc[k])
                    for z in ranked:
                        if cnt[z[0] // 1000, kc[z[1]]] == 1:
                            keep.setdefault(z[0] // 1000, z)
                    window = []
                    for z in keep.values():
                        if stems[z[1]] not in {stems[h[1]] for h in window}:
                            window.append(z)
                            if len(window) == 6:
                                break
                    window = sorted(window) + [a[j]]
                if (
                    len({z[0] // 1000 for z in window}) != 7
                    or len({stems[z[1]] for z in window}) != 7
                ):
                    continue
                h = window[:-1]
                if len({z[2] for z in h}) != 2:
                    continue
                matches = [z for z in h if kc[z[1]] == kc[k]]
                g = 1 - matches[-1][-1] if matches else 2
                candidates[i].append((uid, t, k, h, g))
    meta = {
        "seed": seed,
        "files": files,
        "exclude_entire_gold_history": all_history,
        "excluded_students": len(users),
        "eligible_questions": len(kc),
        "pools": {},
    }
    meta["longitudinal"] = longitudinal
    meta["by_concept"] = by_concept
    meta["retrieve"] = retrieve
    meta["metadata_history"] = metadata_history
    meta["code"] = digest(Path(__file__))
    seen = set()
    for name, items, n in zip(("cal", "confirm"), candidates, (64, 192), strict=True):
        rng.shuffle(items)
        count = Counter()
        cap = Counter()
        pool = []
        possible = Counter(z[-1] for z in items)
        for uid, t, k, h, g in sorted(items, key=lambda v: possible[v[-1]]):
            if uid in users or count[g] >= n or cap[kc[k]] >= 24:
                continue
            users.add(uid)
            cap[kc[k]] += 1
            count[g] += 1
            rng.shuffle(h)
            pool.append(
                {
                    "uid": uid,
                    "id": uid + "_kc",
                    "k": k,
                    "t": t,
                    "stem": q[k]["content"],
                    "skill": kc[k],
                    "history": h,
                    "concepts": [kc[z[1]] for z in h],
                    "g": g,
                }
            )
        rng.shuffle(pool)
        used = {stems[k] for x in pool for k in [x["k"]] + [z[1] for z in x["history"]]}
        assert not used.intersection(seen | ban)
        seen.update(used)
        path = out / (name + ".json")
        path.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf8")
        meta["pools"][name] = {
            "available": possible,
            "selected": count,
            "concepts": len(cap),
            "students": len(pool),
            "sha": digest(path),
            "full": len(pool) == 3 * n,
        }
    (out / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(len(kc), meta["pools"])


if __name__ == "__main__":
    inventory(
        Path(sys.argv[1]),
        "--all-history" in sys.argv,
        "--longitudinal" in sys.argv,
        "--by-concept" in sys.argv,
        "--retrieve" in sys.argv,
        "--metadata-history" in sys.argv,
    )
