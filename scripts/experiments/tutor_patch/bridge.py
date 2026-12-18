"""Fixed critics on archived follow-up generations. No score access or label-dependent choices."""

import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from hashlib import sha256
from .contrast import H, load, dump, rows, score, digest, write
from .transfer import interval, win, ends
from .prepare import G
import numpy as np


def run(out):
    out.mkdir()
    root = out.parent
    src = H.parent / "plan_bridge_20261216_r1"
    keys = ["blankjoint", "blanksft", "joint314", "sft314"]
    labels = src / "final_math01/labels.json"
    files = [src / k / "responses.jsonl" for k in keys]
    raw = {m: rows(f) for m, f in zip(keys, files)}
    ids = [x["id"] for x in rows(G / "generate/responses.jsonl")]
    assert all([x["id"] for x in arr] == ids for arr in raw.values())
    for f in [root / "stable01/lock.json", root / "cfit01/lock.json"]:
        for file, h in load(f).items():
            assert digest(Path(file)) == h
    coeff = {
        k: (k.split("_")[0], v["w"])
        for k, v in load(root / "cfit01/weights.json").items()
    }
    for m in ("live", "fixed", "len", "random", "no_task"):
        kind = m if m in ("no_task", "len") else "rich"
        names = load(root / f"stable01/{kind}_features.json")
        w = load(root / f"stable01/1216/{m}.json")["weights"]["3"]
        coeff[m] = (kind, dict(zip(names, w, strict=True)))
    dev = rows(H / "pack02/all.jsonl")[:140]
    preds = []
    for i, x in enumerate(dev):
        if x["image"]:
            continue
        for k in keys:
            t = raw[k][i]["content"]
            r = dict(t=t, stem=x["stem"], ends=ends(t))
            risks = {m: score(r, kind, w)["risk"] for m, (kind, w) in coeff.items()}
            risks.update(short=len(t), long=-len(t))
            preds.append(
                dict(
                    i=i + 1,
                    q=x["q"],
                    arm=k,
                    hash=sha256(t.encode()).hexdigest(),
                    risks=risks,
                )
            )
    assert len(preds) == 344
    write(out / "predictions.jsonl", preds)
    data = {x["i"] + 1: x for x in load(labels)}
    assert len(data) == 86
    group = defaultdict(dict)
    for x in rows(out / "predictions.jsonl"):
        i = x["i"]
        a = data[i]["arms"][x["arm"]]
        assert a["hash"] == x["hash"] and data[i]["q"] == x["q"]
        group[i][x["arm"]] = dict(x, label=a["label"])
    results = {}
    for tag, arms in [("all", keys), ("blank", keys[:2]), ("plan", keys[2:])]:
        table = {}
        for method in risks:
            selected = Counter()
            qs = []
            values = []
            n = 0
            for i, g in group.items():
                pool = [g[k] for k in arms]
                chosen = min(pool, key=lambda r: r["risks"][method])
                selected[chosen["label"]] += 1
                a, b = (
                    [r["risks"][method] for r in pool if r["label"] == label]
                    for label in ["E", "P"]
                )
                if not a or not b:
                    continue
                pairs = [win(round(j, 10), round(k, 10)) for j, k in product(a, b)]
                n += len(pairs)
                qs.append(chosen["q"])
                values.append(float(np.mean(pairs)))
            table[method] = dict(
                metric=interval(qs, values), pairs=n, selected=selected
            )
        results[tag] = table
    dump(out / "results.json", results)
    dump(
        out / "inputs.json",
        {
            str(f): digest(f)
            for f in files
            + [
                labels,
                Path(__file__),
                root / "追加复核.md",
                root / "cfit01/lock.json",
                root / "stable01/lock.json",
            ]
        },
    )
    for k in ["rich_both", "live", "fixed", "len", "long", "short"]:
        print(k, results["all"][k])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
