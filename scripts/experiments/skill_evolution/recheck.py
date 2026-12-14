"""Offline, exploratory. All 7B decisions are archived; calibrators do not update 7B."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from aggregate import clustered, parse, read, root
from cases import cases
from prepare import digest
from program import induce
from selection_audit import fit_offset, logp, measure


def time_check():
    b = root.parent / "bridge_opd_20261213_r3"

    def rows(f):
        return [json.loads(a) for a in f.read_text("utf8").splitlines()]

    records = []
    for x, y, z in zip(
        rows(root.parent / "gold_split_20261120/development/prompts.jsonl"),
        rows(b / "time_check.jsonl"),
        rows(b / "paired.jsonl"),
        strict=True,
    ):
        assert x["sample_id"] == y["id"] == z["id"] and z["prediction"] == y["official"]
        past, cur = x["messages"][1]["content"].split("### CURRENT QUESTION\n")
        t = re.search(r"时间: ([0-9T:-]+)", cur)[1]
        history = re.findall(r"时间: ([0-9T:-]+)", past)
        assert all(s <= t for s in history)

        def score(arm, z=z):
            a = z["arms"][arm]["scores"]
            return (
                sum(
                    a[k]
                    for k in (
                        "history_score",
                        "strategy_score",
                        "coherence_score",
                        "comprehension_score",
                    )
                )
                / 4
            )

        records.append(
            {
                **y,
                "same": history.count(t),
                "gold": z["gold"],
                "qid": z["qid"],
                "delta": score("online") - score("fixed"),
                "vs_base": score("online") - score("BASE"),
            }
        )
    result = {}
    for label, sel in [
        ("all", records),
        ("none", [a for a in records if not a["same"]]),
        ("tied", [a for a in records if a["same"]]),
        ("unchanged", [a for a in records if a["strict"] == a["official"]]),
    ]:
        result[label] = {
            "n": len(sel),
            "changed": sum(a["official"] != a["strict"] for a in sel),
            "entries": sum(a["same"] for a in sel),
            "online_fixed": np.mean([a["delta"] for a in sel]),
            "online_base": np.mean([a["vs_base"] for a in sel]),
        }
    labels = sorted({a["gold"] for a in records})
    result["classes"] = labels
    for key in ["official", "strict"]:
        cm = np.zeros((4, 4), dtype=int)
        for a in records:
            cm[labels.index(a["gold"]), labels.index(a[key])] += 1
        result[key] = {
            "cm": cm.tolist(),
            "hit": int(cm.trace()),
            "macro_f1": float((2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()),
            "recall": (cm.diagonal() / cm.sum(1)).tolist(),
        }
    return result, records


def mine():
    summary = []
    for i, folder in enumerate(["probe02", "round02", "round03"], 1):
        views = [c for x in read(root / "data03" / f"source{i}.json") for c in cases(x)]
        pred = read(root / folder / "source.json")
        assert [(x["id"], x["g"]) for x in views] == [(x["id"], x["g"]) for x in pred]
        skill = induce(views, [x["a"] for x in pred])
        assert json.loads(json.dumps(skill)) == read(root / folder / "skill.json")
        errors = Counter(
            x["view"] for x, p in zip(views, pred, strict=True) if x["g"] != p["a"]
        )
        q = read(root / f"round0{i}" / f"evolve42_r{i}_targets.json")
        sub = [x for x in q if x["g"] == 2]
        assert len(sub) == 48 and len(q) == 288
        summary.append(
            {
                "errors": errors,
                "total": sum(errors.values()),
                "selected": skill["program"],
                "top": skill["value"],
                "teacher_no_history": sum(
                    int(np.argmax(x["target"]) == 2) for x in sub
                ),
                "pC_mean": np.mean([x["target"][2] for x in sub]),
                "teacher_present": sum(
                    int(x["g"] != 2 and np.argmax(x["target"]) == x["g"]) for x in q
                ),
            }
        )
    return summary


def folds(xs):
    topics = sorted({x["skill"] for x in xs})
    np.random.default_rng(121313).shuffle(topics)
    return np.array([topics.index(x["skill"]) % 5 for x in xs])


def cv(z, y, fold, shuffle=False):
    a = np.zeros(len(y), dtype=int)
    offsets = []
    for k in range(5):
        train = fold != k
        target = y[train]
        if shuffle:
            target = np.random.default_rng(71 + k).permutation(target)
        offset = fit_offset(z[train], target)
        offsets.append(offset)
        a[~train] = (z[~train] + [0, 0, offset]).argmax(1)
    return a, offsets


def run(out):
    out.mkdir(parents=True, exist_ok=False)

    def save(n, d):
        (out / (n + ".json")).write_text(
            json.dumps(d, ensure_ascii=False, indent=1), encoding="utf8"
        )

    times, detail = time_check()
    save("time", times)
    save("records", detail)
    save("sources", mine())
    xs = read(root / "external01.json")
    fold = folds(xs)
    y = np.array([x["g"] for x in xs])
    assert np.bincount(y).tolist() == [96] * 3
    for x in xs:
        match = [
            z
            for z, c in zip(x["history"], x["concepts"], strict=True)
            if c == x["skill"]
        ]
        assert max(z[0] for z in x["history"]) < x["t"]
        assert x["g"] == (1 - max(match)[2] if match else 2)
    scores = {}
    preds = {}
    ref = {}
    files = [root / "external01.json"]
    for m in [
        "base",
        "evolve1",
        "evolve2",
        "evolve3",
        "raw2",
        "sft2",
        "uniform2",
        "static2",
    ]:
        path = root / "locked01" / f"{m}_kc.json"
        files.append(path)
        rows = read(path)
        a = parse(xs, rows, ref, "a")
        z = logp(np.array([r["p"] for r in rows]))
        assert np.array_equal(a, z.argmax(1))
        b, offsets = cv(z, y, fold)
        neg, _ = cv(z, y, fold, True)
        base = measure(z, y, 0)[0]

        def stats(p):
            return {
                "correct": int((p == y).sum()),
                "cm": np.bincount(3 * y + p, minlength=9).reshape(3, 3).tolist(),
                "false_reject": int(((y != 2) & (p == 2)).sum()),
            }

        scores[m] = {
            "baseline": stats(a),
            "cal": stats(b),
            "shuffle": stats(neg),
            "offsets": offsets,
            "auc": base["auc"],
            "ab": base["ab_on_present"],
            "difference": clustered(
                (b == y) * 1.0 - (a == y), [x["skill"] for x in xs]
            ),
        }
        preds[m] = np.stack([a, b, neg], axis=1).tolist()
    for i, s in enumerate(("baseline", "cal")):
        scores[s + "_vs_sft"] = clustered(
            (np.array(preds["evolve2"])[:, i] == y) * 1.0
            - (np.array(preds["sft2"])[:, i] == y),
            [x["skill"] for x in xs],
        )
    save("scores", scores)
    save(
        "predictions",
        {
            "ids": [x["id"] for x in xs],
            "g": y.tolist(),
            "fold": fold.tolist(),
            "methods": preds,
        },
    )
    b = root.parent / "bridge_opd_20261213_r3"
    files.extend(
        [
            b / "time_check.jsonl",
            b / "paired.jsonl",
            root.parent / "gold_split_20261120/development/prompts.jsonl",
        ]
    )
    for i, f in enumerate(("probe02", "round02", "round03"), 1):
        files.extend(
            [
                root / "data03" / f"source{i}.json",
                root / f / "source.json",
                root / f / "skill.json",
                root / f"round0{i}" / f"evolve42_r{i}_targets.json",
            ]
        )
    save(
        "manifest",
        {
            "status": "complete",
            "files": {str(f): digest(f) for f in files},
            "script": digest(Path(__file__)),
            "seed": 121313,
            "negative_seed": 71,
            "folds": 5,
            "api": 0,
            "updates_7b": 0,
        },
    )
    print(times, mine())
    for m, a in scores.items():
        if "cal" in a:
            print(
                m,
                a["baseline"]["correct"],
                a["cal"]["correct"],
                a["shuffle"]["correct"],
                a["cal"]["cm"],
                a["offsets"],
            )
        else:
            print(m, a)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
