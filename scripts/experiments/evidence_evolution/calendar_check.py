"""Post-hoc forward-in-time XES check. Freeze calibration and training at UTC 2021."""

import csv
import json
import sys
import traceback
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from scripts.experiments.evidence_evolution.confirm import run_trial
from scripts.experiments.evidence_evolution.learn import digest, save


def cut(root, o):
    limit = 1609459200
    users = set(json.loads((root / "reference.json").read_text())["users"])
    old = json.loads((root / "items.json").read_text())
    ref = defaultdict(lambda: [0, 0])
    first = {}
    src = Path(
        "data/xes3g5m/official/XES3G5M/question_level/train_valid_sequences_quelevel.csv"
    )
    with src.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            u = int(row["uid"])
            if u not in users:
                continue
            for k, y, t, m in zip(
                *(
                    row[j].split(",")
                    for j in ("questions", "responses", "timestamps", "selectmasks")
                ),
                strict=True,
            ):
                if (
                    m == "1"
                    and k in old
                    and old[k][0] == 0
                    and y in ("0", "1")
                    and 0 < int(t) // 1000 < limit
                ):
                    first[u, k] = min(
                        first.get((u, k), (limit, 1)), (int(t) // 1000, int(y))
                    )
    for (_, k), (_, y) in first.items():
        ref[k][0] += 1
        ref[k][1] += y
    save(o / "reference.json", {"users": sorted(users), "counts": ref})
    summary = {}
    for s in ("fit", "test"):
        data = np.load(root / (s + ".npz"))
        mask = (data["idx"][:, 1] < limit) == (s == "fit")
        f = o / (s + ".npz")
        np.savez_compressed(f, **{k: data[k][mask] for k in data.files})
        idx = data["idx"][mask]
        summary[s] = [
            len(idx),
            len(np.unique(idx[:, 0])),
            len(np.unique(idx[:, 2])),
            digest(f),
        ]
    save(
        o / "manifest.json",
        {
            "splits": summary,
            "limit": limit,
            "source": digest(src),
            "original": digest(root / "manifest.json"),
        },
    )


if __name__ == "__main__":
    root, o, out = map(Path, sys.argv[1:4])
    o.mkdir(exist_ok=False, parents=True)
    out.mkdir(exist_ok=False, parents=True)
    with (out / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            cut(root, o)
            save(
                out / "lock.json",
                {
                    "inputs": {p.name: digest(p) for p in o.iterdir()},
                    "code": {
                        p.name: digest(p) for p in Path(__file__).parent.glob("*.py")
                    },
                },
            )
            run_trial(o, out, False)
        except Exception:
            traceback.print_exc(file=f)
            raise
