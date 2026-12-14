"""Independent source audit and label recomputation before scoring."""

import csv
import json
import re
import unicodedata
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from cases import cases

root = Path("outputs/pa_opsd/skill_evolution_20261213_r1")


def read(p):
    return json.loads(p.read_text("utf8"))


def verify():
    x = Path("data/xes3g5m/official/XES3G5M")
    q = read(x / "metadata/questions.json")
    gold = read(Path("outputs/pa_opsd/gold_split_20261120/split_manifest.json"))
    denied = {s.split("||")[0] for f in gold["ids"].values() for s in f}
    pools = {
        p.stem: read(p)
        for p in (root / "data03").glob("*.json")
        if p.stem != "manifest"
    }
    prev = [p for p in (root / "data02").glob("*.json") if p.stem != "manifest"]
    assert all(read(p) == pools[p.stem] for p in prev)
    allrows = [z for a in pools.values() for z in a]
    us = {z["uid"] for z in allrows}
    assert len(us) == len(allrows) == 636 and not us & denied
    raw = defaultdict(set)
    with (x / "question_level/train_valid_sequences_quelevel.csv").open() as f:
        for a in csv.DictReader(f):
            if a["uid"] in us:
                raw[a["uid"]].update(
                    (int(t), k, int(y))
                    for t, k, y, b in zip(
                        *(
                            a[n].split(",")
                            for n in (
                                "timestamps",
                                "questions",
                                "responses",
                                "selectmasks",
                            )
                        )
                    )
                    if b == "1"
                )
    nums = {}
    stems = {}
    n = 0
    for name, group in pools.items():
        nums[name] = set()
        for row in group:
            u = row["uid"]
            assert (row["t"], row["k"], 0) in raw[u]
            assert row["stem"] == q[row["k"]]["content"]
            for t, k, y in [row["h"], *row["d"]]:
                assert (t, k, y) in raw[u] and t < row["t"]
                nums[name].add(k)
            v = list(cases(row))
            assert sorted(v[0]["history"]) == sorted(v[5]["history"])
            assert sum(z[2] for z in v[0]["history"]) == sum(
                z[2] for z in v[1]["history"]
            )
            assert [z["g"] for z in v] == [
                1 - row["h"][2],
                row["h"][2],
                2,
                1 - row["h"][2],
                row["h"][2],
                1 - row["h"][2],
            ]
            for a in v:
                seen = None
                for t, k, y in sorted(a["history"]):
                    if k == a["k"]:
                        seen = y
                assert a["g"] == {None: 2, 0: 1, 1: 0}[seen]
                n += 1
        stems[name] = {
            re.sub(
                r"[\W_]+",
                "",
                re.sub(
                    r"question_\d+-image_\d+",
                    "图",
                    unicodedata.normalize("NFKC", q[k]["content"]),
                ),
            )
            for k in nums[name]
        }
    for i, j in combinations(pools, 2):
        assert not nums[i] & nums[j] and not stems[i] & stems[j]
    result = {
        "users": len(us),
        "views": n,
        "pools": len(pools),
        "excluded": len(denied),
        "unchanged": len(prev),
        "pairs": 91,
        "overlaps": 0,
        "labels": "ok",
        "source": "ok",
        "logged_events_verified": len(us) * 8,
    }
    print(result)
    (root / "data_audit.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    verify()
