"""Aggregate fixed-seed Bridge predictions with paired conversation bootstrap."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.experiments.bridge_flan.run import digest, save


def summarize(folder, data):
    config = json.loads((folder / "config.json").read_text())
    assert digest(data.read_bytes()) == config["input_hash"]
    dev = [
        r
        for r in json.loads(data.read_text(encoding="utf8"))["rows"]
        if r["split"] == "dev"
    ]
    truth = np.array([r["gold"] for r in dev])
    groups, inv = np.unique([r["group"] for r in dev], return_inverse=True)
    support = np.bincount(truth, minlength=11)
    draws = np.random.default_rng(20261212).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=2000
    )
    preds = defaultdict(list)
    for line in (folder / "predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        preds[r["seed"]].append(r)
    assert sorted(preds) == config["seeds"]
    results, boots = {}, defaultdict(list)
    for seed, rows in preds.items():
        assert [(r["id"], r["group"], r["gold"]) for r in rows] == [
            (r["id"], r["group"], r["gold"]) for r in dev
        ]
        results[seed] = {}
        for key in rows[0]["pred"]:
            cm = np.zeros((len(groups), 11, 11), dtype=int)
            np.add.at(cm, (inv, truth, [r["pred"][key] for r in rows]), 1)
            all_cm = np.concatenate(
                [
                    cm.sum(0)[None],
                    (draws @ cm.reshape(len(groups), 121)).reshape(-1, 11, 11),
                ]
            )
            diag = all_cm.diagonal(axis1=1, axis2=2)
            scores = (200 * diag / np.maximum(1, all_cm.sum(1) + all_cm.sum(2)))[
                :, support > 0
            ].mean(axis=1)
            boots[key].append(scores[1:])
            results[seed][key] = {
                "f1": scores[0],
                "hits": int(diag[0].sum()),
                "matrix": all_cm[0].tolist(),
            }
    comparisons = {}
    for k in ["anchor", "gold_ce", "fixed_kl"]:
        d = np.mean(boots["online_kl"], axis=0) - np.mean(boots[k], axis=0)
        comparisons[k] = np.percentile(d, [2.5, 97.5]).tolist()
    report = {
        "seeds": results,
        "mean_f1": {
            k: float(np.mean([res[k]["f1"] for res in results.values()])) for k in boots
        },
        "online_minus_baseline_ci": comparisons,
        "support": support.tolist(),
        "groups": len(groups),
    }
    save(folder / "scores.json", report)
    print(report["mean_f1"], comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    summarize(args.folder, args.data)
