import sys
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from scripts.experiments.evidence_evolution.branch import Policy
from scripts.experiments.evidence_evolution.confirm import load
from scripts.experiments.evidence_evolution.learn import digest, save
from scripts.experiments.evidence_evolution.one_path import one, suffix


def exact(a, z, k):
    j, s = a.walk(z, k)
    r = np.broadcast_to(s[:, None], z.shape).copy()
    for i in range(k):
        r[a.p.rows, j[:, i]] = suffix(a, z, j, i, a.p.rows)
    return r


def run(src, root, o):
    p = load(root, "fit", 4096)
    a = Policy(p, np.load(src / "credits42.npz")["branch"][-1])
    z = p.values - p.p
    result = {}
    for k in (4, 8, 16):
        code = {
            "exact": lambda k=k: exact(a, z, k),
            "one": lambda k=k: one(a, z, k, 42)[0],
        }
        data = {n: [] for n in code}
        for step in range(7):
            for n in ["exact", "one"] if step % 2 else ["one", "exact"]:
                t = time.perf_counter()
                v = code[n]()
                dt = time.perf_counter() - t
                assert np.isfinite(v).all()
                if step:
                    data[n].append(dt)
        data["speedup"] = float(np.median(data["exact"]) / np.median(data["one"]))
        print(k, data, flush=True)
        result[k] = data
    save(o / "time.json", result)
    save(
        o / "done.json",
        {
            "data": str(root),
            "model": str(src),
            "rows": p.n,
            "code": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    src, root, out = map(Path, sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            run(src, root, out)
        except Exception:
            traceback.print_exc(file=f)
            raise
