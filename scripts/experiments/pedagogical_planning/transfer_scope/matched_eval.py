from pathlib import Path

import numpy as np

from ..event_readout.score import metrics
from .common import LABELS, go, lines, load, read, sha, write


def run(out, folder):
    p = Path(folder)
    src = p / "matched01/predictions.jsonl"
    assert sha(src) == load(p / "matched01/receipt.json")["digest"]
    result = {}
    rows = list(read(p / "eval02/paired.jsonl"))
    for r, a in zip(rows, read(src), strict=True):
        assert r["id"] == a["id"]
        r["diagnosis"] = {k: LABELS[v] for k, v in a["diagnosis"].items()}
    lines(out / "paired.jsonl", rows)
    for split in ["stage2", "dev"]:
        sub = [r for r in rows if r["split"] == split]
        vals = {k: metrics(sub, k) for k in rows[0]["diagnosis"]}
        result[split] = vals
        for v in ["prefix", "strict"]:
            a = np.array(
                [
                    [stats["correct"], stats["macro"], stats["cm"][3][3]]
                    for k, stats in vals.items()
                    if k.startswith(v + "_matched")
                ]
            )
            assert len(a) == 10
            print(
                split,
                v,
                [
                    (
                        k,
                        vals[v + "_" + k]["correct"],
                        round(vals[v + "_" + k]["macro"], 4),
                        vals[v + "_" + k]["cm"][3][3],
                    )
                    for k in ["replay", "isolate", "external_only"]
                ],
                np.percentile(a, [0, 50, 100], axis=0).round(4).tolist(),
            )
    write(out / "summary.json", result)


if __name__ == "__main__":
    go(run)
