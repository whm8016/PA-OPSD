"""Falsification with destroyed draft-to-supervision correspondence. No new student records."""

from pathlib import Path
import sys
from collections import Counter
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from .policy import init, find, fit, choice, load, dump, write, sha


def slope(diff):
    a = np.asarray(diff)

    def derivative(b):
        return b - 1 - a @ expit(-b * a)

    beta = brentq(derivative, -1000, 1000)
    assert abs(derivative(beta)) < 1e-7
    return beta


def permuted(data, kind, seed):
    rng = np.random.default_rng(seed)
    out = []
    for r in data:
        if kind == "preference" and r.get("peer") is not None:
            ix = rng.permutation(len(r["own"]))
            out.append(dict(r, own=r["own"][ix], peer=r["peer"][ix]))
        elif kind == "order":
            out.append(dict(r, base=rng.permutation(r["base"])))
        else:
            out.append(r)
    return out


def axis(data, ids, sign):
    props = []
    for i in ids:
        r = data[i]
        if r["peer"] is None:
            continue
        b = r["base"]
        k = int(b.argmax() if sign > 0 else b.argmin())
        v, h = r["own"], r["peer"]
        g = np.minimum(v - v[k], h - h[k])
        j = int(g.argmax())
        if g[j] > 1e-10:
            props.append((float(g[j]), i, j, k, float(b[j] - b[k])))
    props.sort(key=lambda t: (-t[0], t[1]))
    assert len(props) >= 24
    return props[:24]


def null(data, parts, kind, seed):
    r = permuted(data, kind, seed)
    rec = {"kind": kind, "seed": seed}
    for name in ("live", "fixed"):
        b = 1.0
        history = []
        D = []
        for ids in parts:
            moves = axis(r, ids, b if name == "live" else 1.0)
            D.extend(p[-1] for p in moves)
            b = slope(D)
            history.append([b, float(-1 - sum(D) / 2)])
        rec[name] = history
        rec[name + "_pick"] = [int((b * z["base"]).argmax()) for z in r[420:]]
    return rec


def wide(data, T, parts, seed):
    train = permuted(data[:420], "preference", seed)
    z = np.zeros(516)
    rec = {"kind": "wide", "seed": seed}
    for name in ("live", "fixed"):
        w = z
        samples = []
        trace = []
        for ids in parts:
            props = find(train, T, ids, w if name == "live" else z, name, seed)
            assert len(props) >= 24
            samples.extend(props[:24])
            w, opt = fit(train, samples)
            trace.append(dict(beta=float(1 + w[-1]), fit=opt, pairs=props[:24]))
        rec[name] = trace
        rec[name + "_pick"] = [choice(v, w) for v in data[420:]]
    return rec


def run(out):
    out.mkdir()
    root = out.parent
    _, data, T = init()
    scans = load(root / "train02/cycles.json")
    records = []
    for s in scans:
        seed = s["seed"]
        parts = [h["train"] for h in s["history"]]
        rec = null(data, parts, "real", seed)
        ws = np.load(root / "match01" / (str(seed) + ".npz"))
        for name in ("live", "fixed"):
            assert abs(rec[name][-1][0] - 1 - ws["axis_" + name][-1]) < 1e-5
        records.append(rec)
    parts = [h["train"] for h in scans[0]["history"]]
    for kind in ("preference", "order"):
        for seed in range(200):
            records.append(null(data, parts, kind, seed))
        print(kind, len(records), flush=True)
    for seed in range(20):
        records.append(wide(data, T, parts, seed))
    f = out / "null.jsonl"
    write(f, records)
    dump(
        out / "lock.json",
        {
            str(p): sha(p)
            for p in (
                root / "反证约定.md",
                root / "train02/lock.json",
                f,
                Path(__file__),
            )
        },
    )
    for k in ["preference", "order", "real", "wide"]:
        group = [v for v in records if v["kind"] == k]

        def sign(v, n):
            h = v[n][-1]
            return (h["beta"] if k == "wide" else h[0]) > 0

        print(
            k, len(group), Counter((sign(v, "live"), sign(v, "fixed")) for v in group)
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
