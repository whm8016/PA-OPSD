"""Reconstruct the exact behavioral intervention and test whether the appropriate decision flips."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from aggregate import clustered, read, root
from prepare import norm


def validate():
    orig = read(root / "external01.json")
    more = read(root / "clock03.json")
    users = {x["uid"] for x in orig + more}
    assert len(users) == 480
    base = Path("data/xes3g5m/official/XES3G5M")
    bank = read(base / "metadata/questions.json")
    events = defaultdict(set)
    with (base / "question_level/train_valid_sequences_quelevel.csv").open() as f:
        for row in csv.DictReader(f):
            u = row["uid"]
            if u in users:
                events[u].update(
                    (int(t), k, int(y))
                    for t, k, y, a in zip(
                        *(
                            row[n].split(",")
                            for n in [
                                "timestamps",
                                "questions",
                                "responses",
                                "selectmasks",
                            ]
                        ),
                        strict=True,
                    )
                    if a == "1"
                )
    uids = {
        s.split("||")[0]
        for v in read(Path("outputs/pa_opsd/gold_split_20261120/split_manifest.json"))[
            "ids"
        ].values()
        for s in v
    }
    old = set()
    for p in (root / "data03").glob("*.json"):
        if p.stem == "manifest":
            continue
        for x in read(p):
            uids.add(x["uid"])
            old.update(z[1] for z in [x["h"], *x["d"]])
    assert not uids & users
    results = []
    for group in (orig, more):
        stems = set()
        for x in group:
            hist = x["history"]
            assert max(z[0] for z in hist) < x["t"]
            for (t, k, y), c in zip(
                hist + [[x["t"], x["k"], 0]], x["concepts"] + [x["skill"]], strict=True
            ):
                assert (t, k, y) in events[x["uid"]]
                assert {a.split("----")[-1].strip() for a in bank[k]["kc_routes"]} == {
                    c
                }
                stems.add(norm(bank[k]["content"]))
            rel = [h for h, c in zip(hist, x["concepts"]) if c == x["skill"]]
            assert (1 - max(rel)[2] if rel else 2) == x["g"]
        assert not {norm(bank[k]["content"]) for k in old} & stems
        results.append(stems)
    print(
        "users",
        len(users),
        "events",
        len(users) * 7,
        "shared eval stems",
        len(results[0] & results[1]),
    )
    return more


def score(xs):
    d = root / "clock_eval01"
    scores = {}
    c = {}
    public = {}
    for f in sorted(d.glob("*_kc.json")):
        tag = f.stem[:-3]
        a = read(f)
        assert len(a) == 3 * len(xs)
        for x, v in zip(xs, [a[i : i + 3] for i in range(0, len(a), 3)], strict=True):
            assert [z["g"] for z in v] == [x["g"], 1 - x["g"], x["g"]]
            for row, s in zip(v, ["real", "switch", "control"], strict=True):
                assert row["id"] == x["id"] + "_" + s
                assert public.setdefault(row["id"], row["tokens"]) == row["tokens"]
                assert np.argmax(row["p"]) == row["a"]
        y = np.array([v["a"] for v in a]).reshape(-1, 3)
        h = np.array([v["a"] == v["g"] for v in a]).reshape(-1, 3)
        c[tag] = h.all(1).astype(float)
        scores[tag] = {
            "n": len(xs),
            "strict": int(c[tag].sum()),
            "counts": h.sum(0).tolist(),
            "response_to_relevant": int(sum(y[:, 0] != y[:, 1])),
            "response_to_other": int(sum(y[:, 0] != y[:, 2])),
        }
    means = {}
    for k in ["adaptive", "random", "fixed"]:
        means[k] = np.mean([c[f"p_{n}_{k}_3"] for n in (42, 314, 2718)], axis=0)
    c.update(means)
    diffs = {
        a + "-" + b: clustered(c[a] - c[b], [x["skill"] for x in xs])
        for a, b in [
            ("adaptive", "random"),
            ("adaptive", "fixed"),
            ("evolve2", "base"),
            ("evolve3", "evolve2"),
            ("evolve2", "p_42_fixed_2"),
        ]
    }
    obj = {
        "scores": scores,
        "means": {k: float(v.mean()) for k, v in means.items()},
        "diffs": diffs,
    }
    (root / "clock.json").write_text(json.dumps(obj, indent=1))
    print({k: v["strict"] for k, v in scores.items()}, obj["means"])


if __name__ == "__main__":
    x = validate()
    if "score" in sys.argv:
        score(x)
