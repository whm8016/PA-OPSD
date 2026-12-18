"""Independent arithmetic on saved pairs, signs, refits and question-level contrasts."""

from pathlib import Path
import sys
from collections import Counter
import numpy as np
from .policy import load, read, dump, sha, SEEDS, OLD, PACK


def verify(out):
    out.mkdir()
    root = out.parent
    for key in ("train02", "match01", "null02", "pool01", "repeat01"):
        for fn, z in load(root / key / "lock.json").items():
            assert sha(Path(fn)) == z
    enc = OLD / "encode01"
    records = read(enc / "rows.jsonl")
    L = dict(zip(load(enc / "texts.json"), np.load(enc / "vectors.npy"), strict=True))
    V = [np.stack([L[k] for k in t["texts"]]).astype(float) for t in records]
    b = [(x @ x.T).mean(1) for x in V]
    T = np.stack([L[t["target"]] for t in records[:420]]).astype(float)
    traces = load(root / "train02/cycles.json")
    extra = load(root / "match01/updates.json")
    audit = []
    for seed, run in zip(SEEDS, traces, strict=True):
        seen = set()
        pools = [h[k] for h in run["history"] for k in ["train", "valid"]]
        assert sorted(sum(pools, [])) == list(range(420))
        for part in pools:
            ids = {records[i]["qid"] for i in part}
            assert ids.isdisjoint(seen)
            seen |= ids
        assert len(seen) == 112 and seen.isdisjoint(r["qid"] for r in records[420:])
        assert len({r["id"].split("||")[0] for r in records}) == 560
        signs = []
        picked = "consensus"
        for t, h in enumerate(run["history"]):
            assert len(h["train"]) == 90 and len(h["valid"]) == 50
            a = h["attempt"]
            assert h["n"] == 24
            fixed = next(
                v
                for v in extra
                if v["key"] == "without_fixed"
                and v["seed"] == seed
                and v["stage"] == t + 1
            )
            assert fixed["pairs"] == a["fixed"]["pairs"]
            for mode in ["fixed", "live"]:
                assert len({p["i"] for p in a[mode]["pairs"]}) == 24
                for p in a[mode]["pairs"]:
                    i = p["i"]
                    plus = p["winner"]
                    minus = p["loser"]
                    assert i in h["train"] and p["q"] == records[i]["qid"]
                    peers = [
                        j for j in h["train"] if j != i and records[j]["qid"] == p["q"]
                    ]
                    assert peers and plus != minus
                    diff = V[i][plus] - V[i][minus]
                    assert abs(diff @ T[i] - p["own"]) < 1e-10 and p["own"] > 0
                    assert (
                        abs(np.mean(T[peers] @ diff) - p["peer"]) < 1e-10
                        and p["peer"] > 0
                    )
                    if mode == "fixed":
                        assert minus == b[i].argmax()
                        signs.append(float((b[i][plus] - b[i][minus]) / 0.03))
            old, new = h["incumbent"], a["live"]["held"]
            if (
                new["own"] > old["own"]
                and new["peer"] >= old["peer"]
                and new["risk"] <= old["risk"]
            ):
                picked = "live" + str(t + 1)
            assert h["after"] == picked
        assert run["kept"] == picked
        assert max(signs) < 0 and -sum(signs) > 2
        audit.append(
            dict(
                seed=seed,
                delta_sum=sum(signs),
                derivative=-1 - sum(signs) / 2,
                kept=picked,
            )
        )
    z = np.load(root / "repeat01/fits.npz")
    assert z["pairs"].shape == (200, 5, 2, 3, 24, 3) and z["grad"].max() < 1e-5
    summary = load(root / "external01/results.json")
    metrics = {}
    for pool in ("main", "six", "four"):
        rows = read(root / "external01" / (pool + ".jsonl"))
        sim = np.load(root / "external01" / (pool + "_null.npy"))
        assert sim.shape == (200, 5, 2, 140)
        assert len(set(v["q"] for v in rows)) == 92
        size = len(rows[0]["text"])
        assert all(len(set(r["text"])) == size for r in rows)
        bands = []
        for i, r in enumerate(rows):
            assert (
                r["id"] == records[i + 420]["id"] and r["q"] == records[i + 420]["qid"]
            )
            counts = Counter()
            for seed in SEEDS:
                pk = r["choice"]
                for n, factor in [("live3", 200), ("fixed3", -200)]:
                    counts[pk[str(seed) + "_" + n]] += factor
                assert pk[str(seed) + "_axis_live"] == pk[str(seed) + "_consensus"]
                if pool == "main":
                    assert pk[str(seed) + "_axis_fixed"] == b[i + 420].argmin()
                    assert pk[str(seed) + "_axis_live"] == b[i + 420].argmax()
            real = dict(counts)
            counts.subtract(sim[:, :, 0, i].ravel().tolist())
            counts.update(sim[:, :, 1, i].ravel().tolist())
            single = []
            for c in (real, counts):
                assert sum(c.values()) == 0
                v = [0.0, 0.0]
                for idx, w in c.items():
                    sc = r["scores"][idx]
                    if sc is None:
                        v[0] += min(w, w * 5)
                        v[1] += max(w, w * 5)
                    else:
                        val = sum(sc[:4]) / 4
                        assert sc[4] == val
                        v[0] += w * val
                        v[1] += w * val
                single.append(v)
            bands.append(single)
        avg = np.array(bands).sum(0) / 140000
        for key, vals in zip(("live3-fixed3", "net"), avg):
            assert np.max(abs(vals - summary[pool]["tests"][key]["bounds"])) < 1e-12
        metrics[pool] = avg.tolist()
    original = read(PACK / "train.jsonl")[396]
    assert "415" in original["reference"] and "415" in original["texts"][0]
    evidence = dict(
        problem=original["public"][1]["content"].split("学情记录")[0],
        reference=original["reference"],
        prior=original["texts"][4],
        proposed=original["texts"][0],
        pair=traces[0]["history"][0]["attempt"]["live"]["pairs"][2],
    )
    dump(out / "example.json", evidence)
    dump(
        out / "verified.json",
        dict(
            cohorts=audit,
            controls=metrics,
            null_solves=int(z["grad"].size),
            max_grad=float(z["grad"].max()),
            hash=sha(root / "external01/results.json"),
            cases=420,
            full=2240,
            independent_human=False,
        ),
    )
    print(audit, metrics)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
