"""Pair on original person, resample by current question. No semantic scoring."""

from collections import Counter
from pathlib import Path
import sys, re
import numpy as np
from .learn import SEEDS
from .model import outcome, options, asks, cut, read_tags
from .pack import load, digest, rows, write, dump, LAB


def report(r, b, orig):
    s = cut(r, b)
    assert b in options(r) and r["t"].startswith(s)
    o = outcome(r, b)
    q = asks(s)
    n = len(r["ends"])
    closed = bool(re.search(r"[?？。！!][）”’]*$", s))
    active = any(asks(cut(r, h)) for h in range(r["p"] or n + 1, b + 1))
    strict = o["ok"] and (b > r["p"] or q)
    return dict(
        **o,
        ask=int(q),
        ending=int(q and o["ok"]),
        active=int(active and o["ok"]),
        closed=int(closed and o["ok"]),
        strict=int(strict),
        chars=len(s),
        stop=int(b < n),
        gain=int(o["ok"] and not orig["ok"]),
        loss=int(orig["ok"] and not o["ok"]),
        from_error=int(o["ok"] and orig["err"]),
        erased=int(orig["err"] and o["empty"]),
        lost_use=int(orig["use"] and not o["use"]),
        **{"b": b},
    )


def interval(qs, x):
    names, indices = np.unique(qs, return_inverse=True)
    ids = np.random.default_rng(1216).integers(len(names), size=(10000, len(names)))
    w = np.bincount(indices)
    totals = np.bincount(indices, weights=x)
    samples = totals[ids].sum(1) / w[ids].sum(1)
    return dict(
        mean=float(np.mean(x)),
        ci=np.quantile(samples, [0.025, 0.975]).tolist(),
        macro=float((totals / w).mean()),
        n=len(x),
        q=len(names),
    )


def summarize(V):
    qs = [r["q"] for r in V]
    names = list(V[0]["scores"])
    counts = {}
    for m in names:
        c = Counter()
        for r in V:
            c.update(r["scores"][m])
        del c["b"]
        counts[m] = dict(c)
    key = [
        "full",
        "static",
        "question",
        "char110",
        "live1",
        "live2",
        "live3",
        "fixed3",
        "shuffle3",
        "random3",
        "length3",
        "all3",
        "kept",
    ]
    diff = {}
    for a, b in [("live3", k) for k in key if k != "live3"] + [
        ("kept", "full"),
        ("kept", "static"),
        ("static", "full"),
        ("all3", "full"),
    ]:
        diff[a + "-" + b] = interval(
            qs, [r["scores"][a]["ok"] - r["scores"][b]["ok"] for r in V]
        )
    return dict(n=len(qs), q=len(set(qs)), counts=counts, delta=diff)


def run(out):
    out.mkdir()
    root = out.parent
    pack = root / "pack02"
    fit = root / "fit01"
    for f in [pack / "lock.json", fit / "lock.json"]:
        for k, h in load(f).items():
            assert digest(Path(k)) == h
    labeled = read_tags(pack, "blind")
    Y = {tuple(k): r for k, r in zip(rows(pack / "key.jsonl"), labeled, strict=True)}
    data = rows(pack / "all.jsonl")
    assert len(Y) == 172
    old = rows(root.parent / "tutor_operation_20261216_r1/review01/old.jsonl")
    old = {(r["i"], r["text"]): r["label"] for r in old if r["j"] in (0, 2)}
    marks = []
    for r in data:
        if r["image"]:
            continue
        key = (r["arm"], r["i"])
        z = Y[key]
        assert all(r[k] == z[k] for k in ["q", "t", "ends", "stem"])
        r.update(z)
        r["prior"] = old.get((r["i"], r["t"]))
        marks.append(r)
    write(out / "labeled.jsonl", marks)
    table = {}
    for seed in SEEDS:
        results = []
        for r, p in zip(data, rows(fit / str(seed) / "choices.jsonl"), strict=True):
            assert all(r[k] == p[k] for k in ["i", "q", "arm"])
            B = options(r)
            if r["image"]:
                assert set(p["picks"].values()) == {B[-1]}
                continue
            y = outcome(r, B[-1])
            best = next((b for b in reversed(B) if outcome(r, b)["ok"]), B[-1])
            scores = {
                k: report(r, b, y) for k, b in dict(p["picks"], oracle=best).items()
            }
            results.append(
                dict(i=r["i"], q=r["q"], arm=r["arm"], scores=scores, prior=r["prior"])
            )
        write(out / f"{seed}.jsonl", results)
        table[seed] = {}
        for arm in ("joint42", "joint314"):
            V = [r for r in results if r["arm"] == arm]
            assert len(V) == 86
            table[seed][arm] = summarize(V)
            A = table[seed][arm]["counts"]
            print(
                seed,
                arm,
                {
                    k: A[k]["ok"]
                    for k in (
                        "full",
                        "live3",
                        "fixed3",
                        "length3",
                        "shuffle3",
                        "all3",
                        "kept",
                        "static",
                        "oracle",
                    )
                },
            )
            if seed == 1216:
                assert sum(r["prior"] is not None for r in V) == 36
                subset = {
                    "previous": [r for r in V if r["prior"]],
                    "single": [r for r in V if not r["prior"]],
                    "drop3816": [r for r in V if r["q"] != "3816"],
                }
                dump(
                    out / (arm + ".json"), {k: summarize(v) for k, v in subset.items()}
                )
    dump(out / "results.json", table)
    dump(
        out / "receipt.json",
        {
            str(f): digest(f)
            for f in [
                Path(__file__),
                fit / "lock.json",
                LAB / "blind.txt",
                out / "results.json",
                out / "labeled.jsonl",
            ]
        },
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
