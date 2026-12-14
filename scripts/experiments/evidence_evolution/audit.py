"""Second implementation of scalar policy, direct pair counting and null experiment."""

import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from scripts.experiments.evidence_evolution.branch import Policy
from scripts.experiments.evidence_evolution.learn import Panel, digest, save


def choose(p, w, r, forbid=-1):
    prob = p.p[r]
    value = 0.0
    chosen = []
    for t in range(4):
        odds = prob / (1 - prob) * np.exp(value / (0.60 + 0.18 * t))
        info = 4 * odds / (1 + odds) ** 2
        ranking = w[p.q[r]] + 0.055 * info
        if forbid >= 0:
            ranking[forbid] = -np.inf
        ranking[chosen] = -np.inf
        j = int(ranking.argmax())
        chosen.append(j)
        value += p.values[r, j] - prob[j]
    return chosen, value / 4


def validate(src, res):
    root = Path(json.loads((src / "done.json").read_text())["source"])
    data = json.loads((root / "items.json").read_text())
    ref = json.loads((root / "reference.json").read_text())
    students = set(ref["users"])
    targets = set()
    for i, name in enumerate(("fit", "dev", "test"), 1):
        with np.load(root / f"{name}.npz") as ar:
            z = ar["idx"]
            a = ar["history"]
            assert np.all(a[:, :, 3] < z[:, None, 1]) and np.all(
                a[:, :, 0] < z[:, None, 1]
            )
            assert np.unique(z[:, [0, 2]], axis=0).shape[0] == len(z)
            assert students.isdisjoint(z[:, 0])
            students.update(z[:, 0])
            gg = set()
            for k in np.unique(z[:, 2]):
                g, b, _ = data[str(k)]
                assert g == i
                gg.add(b)
            assert targets.isdisjoint(gg)
            targets.update(gg)
            for k in np.unique(a[:, :, 1]):
                assert data[str(k)][0] == 0
    p = Panel(root, "test")
    raw = np.load(res / "scores.npz")
    assert np.array_equal(p.idx, raw["idx"])
    s = json.loads((res / "summary.json").read_text())
    parts = [np.where(p.task == t)[0] for t in np.unique(p.task)]
    cases = []
    for rows in parts:
        a = rows[p.label[rows] == 1]
        b = rows[p.label[rows] == 0]
        if len(a) and len(b):
            cases.append((np.repeat(a, len(b)), np.tile(b, len(a))))
    ia, ib = map(np.concatenate, zip(*cases))
    worst = 0
    for k in raw.files:
        if k == "idx":
            continue
        name, seed = k.split("_")
        t = [42, 314, 2718, 7, 97, 2026].index(int(seed))
        v = raw[k]
        x = v[ia] - v[ib]
        auc = (np.count_nonzero(x > 0) + 0.5 * np.count_nonzero(x == 0)) / len(x)
        worst = max(worst, float(abs(auc - s[name]["seeds"][t][0])))
    assert worst < 1e-12
    w = np.load(src / "credits42.npz")["branch"][-1]
    act = np.load(src / "actions42.npz")["branch3"]
    sample = np.random.default_rng(42).choice(p.n, 256, replace=False)
    reference = Policy(p, w).target(p.values - p.p, "branch")[0]
    diff = 0
    for r in sample:
        j, v = choose(p, w, r)
        assert np.array_equal(j, act[r]) and abs(v * 4 - raw["branch3_42"][r]) < 1e-12
        for i in range(32):
            diff = max(diff, float(abs(choose(p, w, r, i)[1] - reference[r, i])))
    assert diff < 1e-12
    return {
        "pairs": len(ia),
        "max_auc_diff": worst,
        "score_vectors": len(raw.files) - 1,
        "independent_branches": len(sample) * 32,
        "max_branch_diff": diff,
        "students_and_target_overlap": 0,
        "time_violations": 0,
    }


def null(root, src, o):
    p = Panel(root, "test", 4096)
    w = np.load(src / "credits42.npz")["branch"][-1]
    a = Policy(p, w)
    record = {}
    js = []
    for signal in (0.0, 0.8):
        for seed in range(8):
            rng = np.random.default_rng(seed + 5000)
            item = p.p
            ability = rng.choice([-1, 1], (len(item), 1))
            # Exactly calibrated marginal p. Common latent sign across a learner-window.
            pr = item + signal * ability * item * (1 - item)
            y = (rng.random(item.shape) < pr).astype(float)
            z = y - item
            seq = a.walk(z, 5)[0]
            j = seq[:, 0]
            js.append(j)
            xy = np.take_along_axis(y, seq, 1)
            zz = np.take_along_axis(z, seq, 1)
            value = zz[:, 0]
            other = a.walk(z, 4, block=j)[0]
            for mode, b, c in [
                ("naive", xy[:, :4], zz[:, :4]),
                ("delete", xy[:, 1:4], zz[:, 1:4]),
                ("replace", xy[:, 1:], zz[:, 1:]),
                (
                    "branch",
                    np.take_along_axis(y, other, 1),
                    np.take_along_axis(z, other, 1),
                ),
            ]:
                for typ, v in [("raw", b.mean(1) - 0.5), ("center", c.mean(1))]:
                    k = f"{signal}_{mode}_{typ}"
                    record.setdefault(k, []).append(value * v)
    stats = {}
    for k, ar in record.items():
        batch = np.array(ar)
        x = batch.ravel()
        stats[k] = [float(x.mean()), float(x.std() / np.sqrt(len(x)))]
    save(o / "null.json", stats)
    np.savez_compressed(
        o / "replicates.npz",
        j=np.stack(js),
        **{k: np.stack(v) for k, v in record.items()},
    )


if __name__ == "__main__":
    src, res, o = map(Path, sys.argv[1:4])
    o.mkdir(parents=True, exist_ok=False)
    with (o / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            audit = validate(src, res)
            save(o / "audit.json", audit)
            root = Path(json.loads((src / "done.json").read_text())["source"])
            null(root, src, o)
            save(
                o / "done.json",
                {
                    "source": str(src),
                    "result": str(res),
                    "code": digest(Path(__file__)),
                },
            )
            print("verified")
        except Exception:
            traceback.print_exc(file=f)
            raise
