"""Control for learning to reject the behavior policy by construction."""

import sys
from pathlib import Path
from itertools import permutations
import numpy as np
from .policy import sha, load, dump, write, choice, fit, find, pair, init


def strongest(data, ids, w, keep=False, exclude=()):
    opts = []
    for i in ids:
        r = data[i]
        if i in exclude or not r["peers"]:
            continue
        b = choice(r, w)
        gains = [
            (min(r["own"][j] - r["own"][k], r["peer"][j] - r["peer"][k]), k, j)
            for k, j in permutations(range(len(r["base"])), 2)
            if not keep or j == b
        ]
        v, k, j = max(gains)
        if v > 1e-10:
            opts.append(pair(data, i, k, j, v))
    return sorted(opts, key=lambda p: (-p["priority"], p["i"]))


def run(out):
    out.mkdir()
    root = out.parent
    src = root / "train02"
    for f, v in load(src / "lock.json").items():
        assert sha(Path(f)) == v
    _, data, T = init()
    files = [root / "追加对照.md", Path(__file__), src / "lock.json"]
    log = []
    for experiment in load(src / "cycles.json"):
        seed = experiment["seed"]
        saved = {}
        for spec in ["without", "axis", "balance", "strong"]:
            part = {"without": slice(None, -1), "axis": slice(-1, None)}.get(
                spec, slice(None)
            )
            train = [dict(r, X=r["X"][:, part]) for r in data[:420]]
            z = np.zeros(train[0]["X"].shape[1])
            ws = {"fixed": z, "live": z} if spec != "strong" else {"fixed": z}
            allpairs = {k: [] for k in ws}
            for h in experiment["history"]:
                ids = h["train"]
                budget = h["n"]
                props = {}
                for mode in ws:
                    w = ws[mode] if mode == "live" else z
                    if spec == "strong":
                        props[mode] = strongest(train, ids, w)[:budget]
                        continue
                    moves = find(train, T, ids, w, mode, seed + h["round"] - 1)
                    if spec == "balance":
                        moves = moves[: budget // 2]
                        stays = strongest(train, ids, w, True, {p["i"] for p in moves})
                        assert len(stays) >= budget // 2 and len(moves) == budget // 2
                        props[mode] = moves + stays[: budget // 2]
                    else:
                        props[mode] = moves[:budget]
                assert all(len(v) == budget for v in props.values())
                for mode in ws:
                    key = spec + "_" + mode
                    allpairs[mode] += props[mode]
                    ws[mode], meta = fit(train, allpairs[mode])
                    theta = np.zeros(516)
                    theta[part] = ws[mode]
                    saved[key] = theta
                    log.append(
                        dict(
                            seed=seed,
                            stage=h["round"],
                            key=key,
                            pairs=props[mode],
                            meta=meta,
                        )
                    )
                if h["round"] == 1 and len(ws) == 2:
                    assert np.array_equal(ws["live"], ws["fixed"])
        f = out / (str(seed) + ".npz")
        np.savez(f, **saved)
        with np.load(f) as weights:
            fresh = {k: weights[k] for k in weights.files}
        picks = [
            dict(id=r["id"], pick={k: choice(r, w) for k, w in fresh.items()})
            for r in data[420:]
        ]
        dest = out / (str(seed) + ".jsonl")
        write(dest, picks)
        files.extend([dest, f])
        print(seed, {k: round(t[-1] + 1, 4) for k, t in saved.items()}, flush=True)
    dump(out / "updates.json", log)
    files.append(out / "updates.json")
    dump(out / "lock.json", {str(p): sha(p) for p in files})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
