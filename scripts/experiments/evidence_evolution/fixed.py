"""Fixed-bank fresh learner replication, replay frozen models only."""

import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.experiments.evidence_evolution.branch import Policy
from scripts.experiments.evidence_evolution.confirm import SEEDS
from scripts.experiments.evidence_evolution.learn import digest, save
from scripts.experiments.evidence_evolution.score import compare, influence


def execute(src, root, o):
    assert (
        digest(root / "test.npz")
        == json.loads((root / "manifest.json").read_text())["splits"]["test"][-1]
    )
    ar = np.load(root / "test.npz")
    idx = ar["idx"]
    hist = ar["history"]
    p = SimpleNamespace(
        idx=idx, task=np.unique(idx[:, 2], return_inverse=True)[1].ravel()
    )
    table = np.zeros((20000, 2))
    for k, v in json.loads((root / "reference.json").read_text())["counts"].items():
        table[int(k)] = v
    chance = (table[:, 1] + 4) / (table[:, 0] + 6)
    group = np.unique(idx[:, 0], return_inverse=True)[1].ravel()
    panels = ["branch1", "branch2", "branch3", "static3", "rest3", "delete3", "parent"]
    pred = {k: [] for k in panels}
    files = [src / f"credits{s}.npz" for s in SEEDS]
    save(
        o / "lock.json",
        {str(f): digest(f) for f in [*files, Path(__file__), root / "manifest.json"]},
    )
    for seed, file in zip(SEEDS, files, strict=True):
        data = np.load(file)
        actions = {}
        for arm in panels:
            if arm == "parent" and seed != 42:
                continue
            w = None if arm == "parent" else data[arm[:-1]][int(arm[-1]) - 1]
            chunks = []
            value = []
            for i in range(0, len(idx), 20000):
                batch = hist[i : i + 20000]
                q = batch[:, :, 1]
                a = SimpleNamespace(p=chance[q], q=q)
                j, s = Policy(a, w).walk(batch[:, :, 2] - a.p, 4)
                chunks.append(j.astype(np.int8))
                value.append(s * 4)
            actions[arm] = np.concatenate(chunks)
            pred[arm].append(np.concatenate(value))
        np.savez_compressed(o / f"choices{seed}.npz", **actions)
        print(seed, flush=True)
    np.savez_compressed(o / "scores.npz", **pred)
    p.label = idx[:, 3]
    result = {}
    iu = {}
    auc = {}
    for arm, v in pred.items():
        a, b, r = zip(*(influence(p, z) for z in v))
        iu[arm] = np.mean(r, axis=0)
        auc[arm] = np.asarray(a)
        result[arm] = {
            "avg": float(np.mean(a)),
            "macro": float(np.mean(b)),
            "seeds": list(a),
        }
    for arm in panels:
        d = 100 * (auc["branch3"] - auc[arm]).mean()
        se = 100 * np.linalg.norm(np.bincount(group, weights=iu["branch3"] - iu[arm]))
        both = 100 * compare(p, [iu["branch3"]], [iu[arm]])
        result[arm].update(
            delta=float(d),
            student_ci=[d - 1.96 * se, d + 1.96 * se],
            both_ci=[d - 1.96 * both, d + 1.96 * both],
        )
        print(
            arm,
            result[arm]["avg"],
            d,
            result[arm]["student_ci"],
            result[arm]["both_ci"],
        )
    save(o / "results.json", result)
    save(
        o / "done.json",
        {
            "rows": len(idx),
            "learners": int(group.max() + 1),
            "items": int(p.task.max() + 1),
            "source": str(src),
            "data": str(root),
        },
    )


if __name__ == "__main__":
    src, root, o = map(Path, sys.argv[1:4])
    o.mkdir(exist_ok=False, parents=True)
    with (o / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            execute(src, root, o)
        except Exception:
            traceback.print_exc(file=f)
            raise
