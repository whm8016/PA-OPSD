"""Pre-locked comparison. Separate file for scoring; hide targets here."""

import json
import sys
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from scripts.experiments.evidence_evolution.branch import K, Policy, train
from scripts.experiments.evidence_evolution.learn import Panel, digest, run, save

SEEDS = [42, 314, 2718, 7, 97, 2026]


def load(root, split, n=None):
    m = json.loads((root / "manifest.json").read_text())
    assert digest(root / (split + ".npz")) == m["splits"][split][-1]
    p = Panel(root, split, n)
    p.idx[:, 3] = -1
    assert (p.label == -1).all()
    return p


def ctrl(p, agent):
    z = p.values - p.p
    j = agent.walk(z, K)[0]
    raw = {"columns": j}
    for mode in ["naive", "delete", "replace", "branch", "rest"]:
        r = agent.target(z, mode)[0]
        dif = []
        for i in range(K):
            key = p.rows, j[:, i]
            zz = z.copy()
            zz[key] += 1 - 2 * p.values[key]
            r2 = agent.target(zz, mode)[0]
            dif.append(abs(r2[key] - r[key]))
        raw[mode] = np.stack(dif, 1)
    assert raw["branch"].max() < 1e-10
    return raw


def shuffle(p):
    key = p.idx[:, 0, None] * 100000 + p.q
    u, ix, rev = np.unique(key, return_index=True, return_inverse=True)
    v = p.values.ravel()[ix]
    assert (v[rev.reshape(p.q.shape)] == p.values).all()
    g = u % 100000
    a = np.argsort(g, kind="stable")
    b = np.lexsort((np.random.default_rng(42).random(len(u)), g))
    assert np.array_equal(g[a], g[b])
    yy = v.copy()
    yy[a] = v[b]
    return yy[rev.reshape(p.q.shape)]


def run_trial(root, o, small):
    p = load(root, "fit", 2500 if small else None)
    d = load(root, "dev" if small else "test", 1800 if small else None)
    start = time.monotonic()
    for seed in [42] if small else SEEDS:
        ws, logs = train(p, seed)
        save(o / f"train{seed}.json", logs)
        np.savez_compressed(o / f"credits{seed}.npz", **ws)
        output = {}
        for name, history in ws.items():
            for i, w in enumerate(history, 1):
                j, _ = Policy(d, w).walk(d.values - d.p, K)
                output[name + str(i)] = j.astype(np.int8)
        output["random"] = run(d, "random", seed).astype(np.int8)
        if seed == 42:
            for arm in ("recent", "match", "entropy", "fisher"):
                output[arm] = run(d, arm, seed).astype(np.int8)
            output["parent"] = Policy(d).walk(d.values - d.p, K)[0].astype(np.int8)
            w = ws["branch"][-1]
            j = output["branch3"]
            hide = np.ones_like(d.p, bool)
            hide[d.rows[:, None], j] = False
            masked = (d.values - d.p).copy()
            masked[hide] = np.nan
            saved = np.load(o / f"credits{seed}.npz")["branch"][-1]
            jj, s = Policy(d, saved).walk(masked, K)
            assert np.isfinite(s).all() and np.array_equal(j, jj)
            for stage, vec in (("initial", None), ("final", w)):
                data = ctrl(d, Policy(d, vec))
                np.savez_compressed(o / f"flip_{stage}.npz", **data)
                print(
                    stage,
                    {
                        k: (v > 1e-10).mean(0).round(4).tolist()
                        for k, v in data.items()
                        if k != "columns"
                    },
                )
            yy = shuffle(d)
            output["shuffle"] = Policy(d, w).walk(yy - d.p, K)[0].astype(np.int8)
            output["shuffled_y"] = yy.astype(np.int8)
        np.savez_compressed(o / f"actions{seed}.npz", **output)
        print(seed, len(j), round(time.monotonic() - start, 2), flush=True)
    save(
        o / "done.json",
        {
            "elapsed": time.monotonic() - start,
            "source": str(root),
            "smoke": small,
            "targets_masked": True,
            "api": 0,
        },
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            save(
                out / "lock.json",
                {
                    "code": {
                        p.name: digest(p) for p in Path(__file__).parent.glob("*.py")
                    },
                    "inputs": {
                        p.name: digest(p) for p in root.iterdir() if p.is_file()
                    },
                },
            )
            run_trial(root, out, "smoke" in sys.argv)
        except Exception:
            traceback.print_exc(file=f)
            raise
