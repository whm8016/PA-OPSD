"""Post-hoc CPU diagnostics for the archived practice study. No weight changes."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from aggregate import clustered, parse, read, root
from selection_margin import panels
from selection_margin import scores as replay

SEEDS = (42, 314, 2718)
ARMS = ("random", "adaptive", "fixed")


def soft(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def choose(p, y):
    # Equivalent to challenge.pick, summing two 1-p_gold per candidate.
    v = 1 - np.take_along_axis(p, y[..., None], axis=-1)[..., 0]
    return v.reshape(-1, 2, 3, 2).sum(-1).argmax(1)


def logp(p):
    assert np.all(p > 0) and np.allclose(p.sum(-1), 1)
    return np.log(p)


def fit_offset(z, y):
    grid = np.arange(-96, 97) / 8
    pred = (z[None] + grid[:, None, None] * np.array([0, 0, 1])).argmax(-1)
    hit = (pred == y).sum(1)
    return float(min(grid[hit == hit.max()], key=abs))


def measure(z, y, offset):
    a = z.argmax(1)
    b = (z + [0, 0, offset]).argmax(1)
    d = z[:, 2] - z[:, :2].max(1)
    auc = (1 + np.sign(d[y == 2, None] - d[None, y != 2]).mean()) / 2

    def cm(p):
        return np.bincount(y * 3 + p, minlength=9).reshape(3, 3).tolist()

    return {
        "raw": int((a == y).sum()),
        "shift": int((b == y).sum()),
        "cm": cm(a),
        "cm_shift": cm(b),
        "auc": float(auc),
        "ab_on_present": int((z[:, :2].argmax(1) == y).sum()),
    }, np.stack([a, b], axis=1)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    inputs = {}

    def get(path):
        inputs[path] = hashlib.sha256((root / path).read_bytes()).hexdigest()
        return read(root / path)

    pools = [get(n + "01.json") for n in ("external", "fresh")]
    assert not ({r["uid"] for r in pools[0]} & {r["uid"] for r in pools[1]})
    for pool in pools:
        assert len({r["uid"] for r in pool}) == 288
        assert np.bincount([r["g"] for r in pool]).tolist() == [96] * 3
        for r in pool:
            matches = [
                h
                for h, c in zip(r["history"], r["concepts"], strict=True)
                if c == r["skill"]
            ]
            assert max(h[0] for h in r["history"]) < r["t"]
            assert r["g"] == (1 - max(matches)[2] if matches else 2)
    info = {
        k: len({r[k] for r in pools[0]} & {r[k] for r in pools[1]})
        for k in ("uid", "k", "stem", "skill")
    }
    tab, ref, common, decisions = {}, {}, {}, {}
    panel_ids = {}
    for i in range(1, 4):
        for r in get(f"data03/learn{i}.json"):
            p, q = panels(r)
            assert all(
                sorted(a["history"]) == sorted(b["history"])
                for a, b in zip(p, q, strict=True)
            )
            panel_ids[r["uid"]] = [[v["id"] for v in block] for block in [p, q]]
    assert len(panel_ids) == 144
    assert not set(panel_ids).intersection(x["uid"] for pool in pools for x in pool)
    scores = {}
    for arm in ARMS:
        scores[arm] = []
        for seed in SEEDS:
            tag = arm + str(seed)
            traces = [get(f"practice{seed}/{tag}_r{i}_trace.json") for i in (1, 2, 3)]
            assert traces[0]["parent"] == common.setdefault(
                "start", traces[0]["parent"]
            )
            assert all(a["child"] == b["parent"] for a, b in itertools.pairwise(traces))
            steps = [x for t in traces for x in t["steps"]]
            assert len({x["uid"] for x in steps}) == 144
            for x in steps:
                assert x["ps"] == common.setdefault(x["uid"], x["ps"])
            order = [x["uid"] for x in steps]
            assert set(order) == set(panel_ids)
            assert order == common.setdefault(seed, order)
            target = np.array([x["labels"] for x in steps])
            selected = np.array([x["chosen"] for x in steps])
            assert np.array_equal(selected % 6, np.tile(np.arange(6), (144, 1)))
            alt = (selected[:, ::2] >= 6).astype(int)
            data = {
                "alternatives": alt.sum(0).tolist(),
                "labels": np.bincount(
                    np.take_along_axis(target, selected, 1).ravel()
                ).tolist(),
            }
            if arm == "adaptive":
                prob = np.array([x["prob"] for x in steps])
                z = logp(prob)
                orig = choose(prob, target)
                assert np.array_equal(orig, alt)
                data["changed_choices"] = {}
                for c in (-2, 2):
                    changed = choose(soft(z + [0, 0, c]), target) != orig
                    data["changed_choices"][str(c)] = changed.sum(0).tolist()
                rows = [
                    replay(a, b, m)
                    for a, b in zip(z, target, strict=True)
                    for m in (0, 1)
                ]
                t = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
                best = t["cycle"].max(1)
                data["old_pool"] = {
                    "sets": len(best),
                    "ties": int(
                        ((best[:, None] - t["cycle"] <= 1e-6).sum(1) > 1).sum()
                    ),
                    "three_stricter": int((t["cycle"] - t["pair"] > 1e-6).sum()),
                    "missed_max": {
                        k: int(
                            (
                                best - t["cycle"][np.arange(len(best)), v.argmax(1)]
                                > 1e-6
                            ).sum()
                        )
                        for k, v in t.items()
                    },
                }
            row = []
            for j, path in enumerate(
                [
                    f"practice_eval01/p_{seed}_{arm}_3_kc.json",
                    f"fresh_eval01/{tag}_kc.json",
                ]
            ):
                arr = get(path)
                a = parse(pools[j], arr, ref, "a")
                z = logp(np.array([x["p"] for x in arr]))
                y = np.array([r["g"] for r in pools[j]])
                assert np.array_equal(a, z.argmax(1))
                if j == 0:
                    data["offset"] = fit_offset(z, y)
                metrics, pred = measure(z, y, data["offset"])
                data[("external", "fresh")[j]] = metrics
                row.append(pred.tolist())
                if j == 1:
                    scores[arm].append((pred == y[:, None]).astype(float))
            decisions[tag] = row
            tab[tag] = data
    stats = {}
    for arm, mats in scores.items():
        x = np.mean(mats, axis=0)
        stats[arm] = x.mean(0).tolist()
    d = np.mean(scores["random"], 0) - np.mean(scores["adaptive"], 0)
    for j, label in enumerate(("raw_gap", "shift_gap")):
        stats[label] = clustered(d[:, j], [x["skill"] for x in pools[1]])
    stats["gap_reduction"] = clustered(
        d[:, 0] - d[:, 1], [x["skill"] for x in pools[1]]
    )
    for name, obj in [
        (
            "manifest",
            {
                "source": str(root),
                "sha256": inputs,
                "overlap": info,
                "ids": [[x["id"] for x in p] for p in pools],
                "grid": [-12, 12, 0.125],
                "seeds": SEEDS,
            },
        ),
        ("predictions", decisions),
        ("panels", panel_ids),
        ("summary", {"scores": stats, "runs": tab}),
    ]:
        (out / f"{name}.json").write_text(json.dumps(obj, indent=1), encoding="utf8")
    print(json.dumps(stats, indent=1))
    for k, v in tab.items():
        print(k, v.get("changed_choices"), v["alternatives"], v["offset"], v["fresh"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
