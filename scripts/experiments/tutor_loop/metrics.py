"""Offline paired audit for verifiable parts only. No call to a semantic judge."""

import sys, json
from pathlib import Path
from collections import Counter
import numpy as np
from . import task as t
from .prepare import write


def pair(a, b):
    u = np.array(a, dtype=float) - np.array(b, dtype=float)
    ci = np.quantile(
        np.random.default_rng(42).choice(u, (10000, len(u))).mean(axis=1),
        [0.025, 0.975],
    ).tolist()
    return dict(
        delta=float(u.mean()),
        ci=ci,
        up=int((u > 0).sum()),
        down=int((u < 0).sum()),
        n=len(u),
    )


def count(xs):
    return {
        "n": len(xs),
        **{
            k: sum(int(z[k]) for z in xs)
            for k in ("hit", "miss", "false", "leak", "ask", "ok")
        },
        "cap": sum(len(z["tokens"]) == 64 for z in xs),
    }


def recheck(res, xs):
    assert len(res) == len(xs)
    for z, x in zip(res, xs, strict=True):
        assert z["uid"] == x["uid"] and z["view"] == x.get("view", "real")
        assert sorted(t.truth(x)) == z["gold"]
        assert all(z[k] == v for k, v in t.check(x, z["text"]).items())


def cycle(root):
    d = root / "cycle01/result"
    hist = t.read(d / "history.json")
    summary = {}
    for i in range(1, 4):
        a = f"r{i}_"

        def read(tag):
            return t.read(d / (a + tag + ".json"))

        info = summary[str(i)] = {}
        for tag, split in [("source", "source"), ("off", "gate"), ("on", "gate")]:
            z = read(tag)
            recheck(z, list(t.views(t.read(root / f"panel01/{split}{i}.json"), False)))
            info[tag] = count(z)
        assert (
            info["on"]["ok"] - info["off"]["ok"]
            == hist[i - 1]["admission"]["change"]["ok"]
        )
        info["rule"] = read("rule")["lesson"]
        if hist[i - 1]["admission"]["accepted"]:
            for tag in ["before", "skill_confirm", "plain_confirm", "sft_confirm"]:
                z = read(tag)
                recheck(
                    z, list(t.views(t.read(root / f"panel01/confirm{i}.json"), False))
                )
                assert [x["prompt"] for x in z] == [x["prompt"] for x in read("before")]
                info[tag] = count(z)
                info[tag]["both"] = sum(
                    x["ok"] and y["ok"] for x, y in zip(z[::2], z[1::2], strict=True)
                )
                arr = lambda xs: np.array([y["ok"] for y in xs]).reshape(-1, 2).mean(1)
                info[tag]["vs_parent"] = pair(arr(z), arr(read("before")))
                if tag != "before":
                    assert np.allclose(
                        info[tag]["vs_parent"]["ci"],
                        hist[i - 1][tag.split("_")[0]]["ci"],
                    )
    write(root / "cycles_review.json", summary)
    for i, a in summary.items():
        print(i, {k: v["ok"] for k, v in a.items() if isinstance(v, dict)})


def hold_cases(hold):
    for x in hold:
        yield from t.views([x])
        if any(not y and set(t.kc(x["k"])).isdisjoint(t.kc(j)) for j, y, s in x["h"]):
            yield dict(
                x,
                view="swap",
                h=[
                    [j, int(set(t.kc(x["k"])).isdisjoint(t.kc(j))), s]
                    for j, y, s in x["h"]
                ],
            )
        yield dict(
            x,
            view="control",
            h=[
                [j, int(bool(y and set(t.kc(x["k"])).intersection(t.kc(j)))), s]
                for j, y, s in x["h"]
            ],
        )


def held(root, with_demo):
    p = root / "panel01"
    hold = t.read(p / "hold.json")
    xs = list(hold_cases(hold))
    dev = t.read(p / "dev.json")
    uids = [x["uid"] for x in hold]
    d = root / "read04/result"
    results = {}
    metrics = {}
    ps = {}
    for arm in ["parent", "retrieval", "skill", "sft", "plain"] + (
        ["demo"] if with_demo else []
    ):
        path = root / "demo02/result" if arm == "demo" else d
        data = t.read(path / (arm + "_hold.json"))
        recheck(data, xs)
        if arm == "parent":
            ps["hold"] = [x["prompt"] for x in data]
        if arm != "retrieval":
            assert ps["hold"] == [x["prompt"] for x in data]
        y = {(v["uid"], v["view"]): v for v in data}
        assert len(y) == len(xs) == 573

        def allgood(views, k, us=uids):
            return [int(all(y[(u, v)][k] for v in views)) for u in us]

        swaps = [u for u in uids if (u, "swap") in y]
        assert len(swaps) == 93
        info = results[arm] = {
            v: count([z for z in data if z["view"] == v])
            for v in sorted({z["view"] for z in data})
        }
        m = metrics[arm] = {}
        for tag, views, us in [
            ("pair", ["real", "changed"], uids),
            ("order", ["real", "changed", "reverse", "negative_reverse"], uids),
            ("constant2", ["real", "swap"], swaps),
            ("constant1", ["changed", "control"], uids),
        ]:
            for k in ("hit", "ok"):
                m[tag + "_" + k] = allgood(views, k, us)
        for k in ("hit", "ok"):
            m["four_mean_" + k] = (
                np.array(
                    [
                        allgood([v], k)
                        for v in ["real", "changed", "reverse", "negative_reverse"]
                    ]
                )
                .mean(axis=0)
                .tolist()
            )
        if arm != "retrieval":
            z = t.read(path / (arm + "_transfer.json"))
            recheck(z, dev)
            if arm == "parent":
                ps["dev"] = [x["prompt"] for x in z]
            assert ps["dev"] == [x["prompt"] for x in z]
            for flag in [True, False]:
                vals = [x for x in z if bool(x["gold"]) == flag]
                info["dev_" + str(flag)] = count(vals)
            for k in ("hit", "ok"):
                m["dev_" + k] = [x[k] for x in z]
        info["scores"] = {
            k: dict(n=len(v), total=float(sum(v)), mean=float(np.mean(v)))
            for k, v in m.items()
        }
        print(
            arm, {k: round(float(sum(v)), 2) for k, v in m.items() if k.endswith("ok")}
        )
    cmp = {
        a: {k: pair(metrics["skill"][k], v) for k, v in vals.items()}
        for a, vals in metrics.items()
        if a != "skill"
    }
    means = [
        np.mean(metrics[a]["four_mean_ok"]) for a in ("parent", "retrieval", "skill")
    ]
    den = means[1] - means[0]
    keep = float((means[2] - means[0]) / den) if den > 0 else None
    write(
        root / ("holdout_full.json" if with_demo else "holdout.json"),
        dict(results=results, versus=cmp, retention=keep),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    t.load(root / "panel01")
    if sys.argv[2] == "cycle":
        cycle(root)
    else:
        held(root, sys.argv[2] == "all")
