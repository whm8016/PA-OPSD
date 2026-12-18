"""Freeze all policy variants before reading development grades."""

from pathlib import Path
import sys
from itertools import combinations
import numpy as np
from . import policy as model
from .policy import (
    init,
    measure,
    find,
    pair,
    fit,
    choice,
    split,
    SEEDS,
    OLD,
    PACK,
    sha,
    load,
    dump,
    write,
)

MODES = ["live", "fixed", "own", "wrong", "random"]


def chain(data, T, seed):
    parts = split(data, seed)
    z = np.zeros(516)
    weights = {k: z.copy() for k in MODES}
    pools = {k: [] for k in MODES}
    history = []
    kept = z.copy()
    saved = {"consensus": z}
    prior = "consensus"
    for t in range(3):
        ids, val = parts[2 * t : 2 * t + 2]
        proposals = {
            k: find(data, T, ids, z if k == "fixed" else weights[k], k, seed + t)
            for k in MODES
        }
        size = min(24, *map(len, proposals.values()))
        assert size > 0
        details = {}
        for k, records in proposals.items():
            now = records[:size]
            pools[k] += now
            weights[k], meta = fit(data, pools[k])
            saved[k + str(t + 1)] = weights[k]
            details[k] = dict(
                n=len(records),
                pairs=now,
                optimizer=meta,
                held=measure(data, val, weights[k]),
            )
        new = details["live"]["held"]
        old = measure(data, val, kept)
        passed = (
            new["own"] > old["own"]
            and new["peer"] >= old["peer"]
            and new["risk"] <= old["risk"]
        )
        if passed:
            prior = "live" + str(t + 1)
            kept = weights["live"]
        history.append(
            dict(
                round=t + 1,
                n=size,
                train=ids,
                valid=val,
                attempt=details,
                incumbent=old,
                accept=passed,
                after=prior,
            )
        )
    full = []
    for i in sum(parts[::2], []):
        r = data[i]
        if r["peer"] is None:
            continue
        for k, j in combinations(range(len(r["own"])), 2):
            if r["own"][k] > r["own"][j]:
                k, j = j, k
            if r["own"][j] > r["own"][k]:
                full.append(pair(data, i, k, j, r["own"][j] - r["own"][k]))
    w, meta = fit(data, full)
    assert np.array_equal(saved["live1"], saved["fixed1"])
    return {**saved, "kept": kept, "all_own": w}, dict(
        seed=seed, history=history, full=meta, kept=prior
    )


def run(out):
    out.mkdir()
    root = out.parent
    smoke = load(root / "smoke02/proof.json")
    assert smoke["source"] == sha(Path(model.__file__))
    raw, data, T = init()
    train = data[:420]
    public = data[420:]
    assert all(not {"peers", "peer", "own", "target"} & r.keys() for r in public)
    report = []
    files = []
    for seed in SEEDS:
        ws, result = chain(train, T, seed)
        tag = str(seed)
        f = out / (tag + ".npz")
        np.savez(f, **ws)
        loaded = np.load(f)
        assert all(np.array_equal(v, loaded[k]) for k, v in ws.items())
        rec = []
        for row, r in zip(raw[420:], public, strict=True):
            picks = {k: choice(r, loaded[k]) for k in ws}
            rec.append(
                dict(
                    id=r["id"],
                    q=r["q"],
                    pick=picks,
                    risk=r["risk"],
                    backed=r["backed"],
                    content=row["texts"][picks["live3"]],
                )
            )
        dest = out / (tag + ".jsonl")
        write(dest, rec)
        files.extend([dest, f])
        report.append(result)
        print(
            tag,
            [e["n"] for e in result["history"]],
            result["kept"],
            sum(r["pick"]["live3"] != r["pick"]["fixed3"] for r in rec),
            flush=True,
        )
    dump(out / "cycles.json", report)
    files.extend(
        [
            out / "cycles.json",
            Path(__file__),
            Path(model.__file__),
            root / "预案.md",
            root / "smoke02/proof.json",
            PACK / "manifest.json",
            OLD / "encode01/done.json",
        ]
    )
    dump(out / "lock.json", {str(f): sha(f) for f in files})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
