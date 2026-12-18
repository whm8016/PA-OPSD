"""Run the same preference permutations across all training partitions without reading grades."""

from pathlib import Path
import sys
import numpy as np
from .policy import load, sha, init, fit, find, SEEDS, dump, split
from .placebo import permuted


def vectorize(data):
    return (np.stack([r["base"] for r in data]), np.stack([r["X"] for r in data]))


def run(out):
    out.mkdir()
    root = out.parent
    for fn, v in load(root / "pool01/lock.json").items():
        assert sha(Path(fn)) == v
    _, d, T = init()
    train = d[:420]
    extra = np.load(root / "pool01/weights.npz")
    base, X = vectorize(d[420:])
    traces = np.empty((200, 5, 2, 516), float)
    beta = np.empty((200, 5, 2, 3), float)
    records = np.empty((200, 5, 2, 3, 24, 3), int)
    resid = np.zeros_like(beta)
    parts = [split(train, k)[::2] for k in SEEDS]
    for m in range(200):
        tr = permuted(train, "preference", m)
        for j, gs in enumerate(parts):
            for n, name in enumerate(["live", "fixed"]):
                w = np.zeros(516)
                pool = []
                for t, ids in enumerate(gs):
                    start = w if name == "live" else np.zeros(516)
                    a = find(tr, T, ids, start, name, m + t)[:24]
                    assert len(a) == 24, (m, j, t)
                    pool += a
                    w, opt = fit(tr, pool)
                    beta[m, j, n, t] = 1 + w[-1]
                    resid[m, j, n, t] = opt["grad"]
                    records[m, j, n, t] = [[r["i"], r["winner"], r["loser"]] for r in a]
                traces[m, j, n] = w
                if m < 20 and j == 0:
                    assert np.allclose(
                        w, extra["null" + str(m) + "_" + name], rtol=0, atol=1e-10
                    )
        if m % 20 == 0:
            print(m, flush=True)
    assert np.array_equal(records[:, :, 0, 0], records[:, :, 1, 0])
    assert np.array_equal(beta[:, :, 0, 0], beta[:, :, 1, 0])
    f = out / "fits.npz"
    np.savez_compressed(
        f,
        w=traces,
        beta=beta,
        pairs=records,
        grad=resid,
        choices=(
            (traces.reshape(-1, 516) @ X.reshape(-1, 516).T).reshape(200, 5, 2, 140, 6)
            + base
        ).argmax(-1),
    )
    dump(
        out / "lock.json",
        {
            str(p): sha(p)
            for p in [
                f,
                Path(__file__),
                root / "整组复算约定.md",
                root / "pool01/lock.json",
            ]
        },
    )
    print("max gradient", resid.max())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
