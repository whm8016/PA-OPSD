"""Disjoint XES histories. Only inclusion/exclusion metadata from Gold's split manifest."""

import collections
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"[\W_]+", "", re.sub(r"question_\d+-image_\d+", "图", s))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    gold = Path("outputs/pa_opsd/gold_split_20261120")
    m = gold / "split_manifest.json"
    exclude = {
        j.split("||")[0] for v in json.loads(m.read_text())["ids"].values() for j in v
    }
    base = Path("data/xes3g5m/official/XES3G5M")
    bank = base / "metadata/questions.json"
    q = json.loads(bank.read_text("utf8"))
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
    stems = {k: norm(v["content"]) for k, v in q.items()}
    bad = {stems[k] for k in blocked if k in q}
    allowed = {
        k
        for k, s in stems.items()
        if len(s) >= 4 and s not in bad and len(q[k]["content"]) <= 180
    }
    rng = random.Random(90213)
    src = base / "question_level/train_valid_sequences_quelevel.csv"
    data = []
    for row in csv.DictReader(src.open(encoding="utf8", newline="")):
        uid = row["uid"]
        if uid in exclude:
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
            if a == "1" and k in allowed and y in ("0", "1") and int(t) > 0
        )
        seen = collections.defaultdict(list)
        for i, (t, k, y) in enumerate(seq):
            if not y and len(seen[k]) == 1 and i >= 15 and seen[k][0][0] < t:
                h = seen[k][0]
                ds = [
                    z
                    for z in seq[:i]
                    if z[0] < t and z[1] != k and stems[z[1]] != stems[k]
                ]
                if len(ds) > 9:
                    data.append((uid, t, k, h, ds))
            seen[k].append((t, k, y))
    rng.shuffle(data)
    users = set()
    used = set()
    counts = {}
    # Reserve all source, admission, update and confirmation pools before reading any outcomes.
    specs = [("final", 144), ("confirm1", 64), ("confirm2", 64), ("confirm3", 64)]
    for r in range(1, 4):
        specs += [(f"learn{r}", 48), (f"gate{r}", 24), (f"source{r}", 20)]
    specs.append(("gate4", 24))
    groups = {}
    bystem = collections.Counter(stems[x[2]] for x in data)
    # Allocate target stem blocks, then pack in-pool distractors from other stems.
    targets = set(bystem)
    for name, n in specs:
        selected = []
        hist = collections.Counter()
        ids = collections.Counter()
        assigned = set()
        for limit in (5, 8, 12):
            for uid, t, k, h, ds in data:
                if len(selected) == n:
                    break
                if (
                    uid in users
                    or hist[h[2]] >= n // 2
                    or stems[k] in used
                    or ids[stems[k]] >= limit
                ):
                    continue

                def eligible(z, assigned=assigned, name=name):
                    s = stems[z[1]]
                    return s not in used and (
                        s not in targets or s in assigned or name == "gate4"
                    )

                pool = [z for z in ds if eligible(z)]
                # Keep unique distractor IDs, prefer those already assigned to this pool.
                pool = list({z[1]: z for z in pool}.values())
                rng.shuffle(pool)
                pool.sort(key=lambda z: stems[z[1]] not in assigned)
                other = next((z for z in pool if z[2] != h[2]), None)
                older = next((z for z in pool if z != other and z[0] < h[0]), None)
                if not other or not older:
                    continue
                more = [z for z in pool if z not in (other, older)]
                if len(more) < 4:
                    continue
                distract = [other, older] + more[:4]
                selected.append(
                    {
                        "uid": uid,
                        "t": t,
                        "k": k,
                        "stem": q[k]["content"],
                        "h": h,
                        "d": distract,
                        "order": rng.sample(range(6), 6),
                    }
                )
                users.add(uid)
                hist[h[2]] += 1
                ids[stems[k]] += 1
                assigned.update(stems[z] for z in [k] + [z[1] for z in distract])
        used.update(assigned)
        counts[name] = [len(selected), len(ids), dict(hist), len(assigned)]
        groups[name] = selected
    print(counts, flush=True)
    print(len(data), len(allowed), len(used))
    for name, selected in groups.items():
        (out / f"{name}.json").write_text(
            json.dumps(selected, ensure_ascii=False), encoding="utf8"
        )
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "counts": counts,
                "users": len(users),
                "excluded": len(exclude),
                "blocked": len(blocked),
                "hashes": {
                    str(p): digest(p)
                    for p in [src, bank, m, panel, Path(__file__), *out.glob("*.json")]
                },
            },
            indent=1,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
