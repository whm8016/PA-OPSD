"""Account for common missing scores before drawing question-cluster bootstrap weights."""

import json
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np

from ..harness.cross_scores import KEYS, bounds, stat
from ..lesson_rank.evaluate import bind
from ..lesson_rank.features import panel
from . import freeze
from .freeze import FIRST, NAMES, PACK, SECOND, key, load, read, sha, write


def interval(rows, coef):
    # stat's exact test assumes integer quarter-points. Use the same resampling for mixtures.
    qs, j = np.unique([r["qid"] for r in rows], return_inverse=True)
    z = np.array([bounds(r, coef) for r in rows])
    n = len(qs)
    w = np.random.default_rng(42).multinomial(n, [1 / n] * n, size=10000)
    sums = np.zeros((n, 2, len(KEYS)))
    np.add.at(sums, j, z)
    counts = np.bincount(j)
    b = ((w @ sums.reshape(n, -1)) / (w @ counts)[:, None]).reshape(-1, 2, len(KEYS))
    return {
        "n": len(rows),
        "clusters": n,
        "bounds": z.mean(0).tolist(),
        "ci": [
            np.quantile(b[:, k], p, axis=0).tolist()
            for k, p in enumerate([0.025, 0.975])
        ],
        "equal_q": (sums / counts[:, None, None]).mean(0).tolist(),
    }


def cost(rows, k):
    return dict(
        sources=dict(Counter(r["source"][k] for r in rows)),
        valid=sum(r["scores"][r["source"][k]] is not None for r in rows),
        tokens=sum(sum(r["items"][n]["n"] for n in r["bill"][k]) for r in rows),
        prompts=sum(sum(r["items"][n]["prompt"] for n in r["bill"][k]) for r in rows),
        generations=sum(len(r["bill"][k]) for r in rows),
        unclosed=sum(not r["items"][r["source"][k]]["ends"] for r in rows),
        backed=sum(r["x"][r["source"][k]]["hist_only"] for r in rows),
        off=sum(r["x"][r["source"][k]]["hist_off"] for r in rows),
        **stat(rows, {k: 1}),
    )


def compare(rows, k, a):
    changed = [r for r in rows if r["source"][k] != a]
    co = {k: 1, a: -1}
    ok = [r for r in changed if all(r["scores"][r["source"][x]] for x in co)]
    return {
        "changes": len(changed),
        "delta": stat(rows, co),
        "on_changes": stat(changed, co),
        "observed": stat(ok, co),
    }


def report(d, out):
    assert __debug__
    out.mkdir()
    lock = load(d / "lock.json")
    assert lock["input"] == sha(PACK / "public.jsonl") and lock["code"] == sha(
        Path(freeze.__file__)
    )
    assert (
        lock["config"] == sha(PACK / "manifest.json")
        and lock["choices"] == sha(d / "choices.jsonl")
        and lock["plan"] == sha(d.parent / "预案.md")
    )
    pub = read(PACK / "public.jsonl")
    rows = read(d / "choices.jsonl")
    cache, meta = bind(pub, load(PACK / "manifest.json"))
    for r, v in zip(rows, pub, strict=True):
        assert r["id"] == v["id"]
        r["scores"] = {k: c.get(r["id"]) for k, c in cache.items()}
        r["x"] = {
            k: {t: s["x"][t] for t in ["hist_off", "hist_only"]}
            for k, s in zip(NAMES, panel(v["public"], v["texts"]), strict=True)
        }
        r["before"] = v["texts"][0]
        r["after"] = v["texts"][NAMES.index(r["source"]["main"])]
        if r["source"]["main"] == FIRST:
            assert r["before"] == r["after"]
    write(out / "paired.jsonl", rows)
    arms = {k: cost(rows, k) for k in [*NAMES, "main", "cap", "six"]}
    pairs = {k: compare(rows, k, FIRST) for k in ["main", "cap", "six"]}
    avg = Counter()
    adj = Counter()
    for a, b in permutations(NAMES, 2):
        k = key(a, b)
        p = pairs[k] = compare(rows, k, a)
        rate = p["changes"] / len(rows)
        co = {k: 1, a: -(1 - rate), b: -rate}
        p["vs_random"] = interval(rows, co)
        for name, w in co.items():
            adj[name] += w / 30
        avg[k] += 1 / 30
        avg[a] -= 1 / 30
    result = {
        "receipts": meta,
        "lock": lock,
        "code": sha(Path(__file__)),
        "keys": KEYS,
        "arms": arms,
        "pairs": pairs,
        "average": interval(rows, avg),
        "vs_random": interval(rows, adj),
        "primary_vs_random": pairs[key(FIRST, SECOND)]["vs_random"],
    }
    assert pairs[key(FIRST, SECOND)]["delta"] == pairs["main"]["delta"]
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), "utf8"
    )
    for k in [FIRST, "main", "cap", "six"]:
        print(
            k,
            arms[k]["generations"],
            arms[k]["tokens"],
            [x[4] for x in arms[k]["bounds"]],
        )
    for k, s in [
        *((k, pairs[k]["delta"]) for k in ("main", "cap", "six")),
        *((k, result[k]) for k in ("average", "vs_random", "primary_vs_random")),
    ]:
        print(k, [x[4] for x in s["bounds"]], [x[4] for x in s["ci"]])


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:3]))
