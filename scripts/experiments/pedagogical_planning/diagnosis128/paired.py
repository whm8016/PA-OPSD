"""Paired offline diagnosis audit. Recompute label union in each resample."""

from collections import Counter
import sys, shutil, traceback
import numpy as np
from .run import b, ROOT
from .control import checked
from ..structure128.score import metric, unique


def stats(g, p, w):
    g, p = np.asarray(g), np.asarray(p)
    assert len(g) == len(p) == w.shape[1] and np.all(w.sum(1) > 0)
    lab = b.LABELS + [""]
    den = np.array([w @ ((g == z) * 1.0 + (p == z)) for z in lab])
    tp = np.array([w @ ((g == z) & (p == z)) for z in lab])
    f = 2 * tp / np.maximum(1, den)
    return dict(
        acc=(w @ (g == p)) / w.sum(1),
        macro=f.sum(0) / (den > 0).sum(0),
        four=f[:4].mean(0),
    )


def compare(out, tags):
    panel = b.load(b.ROOT / "data01/panel.json")["dev"]
    meta = {
        r["id"]: r for r in b.rows(b.LAST / "local_only.jsonl") if r["split"] == "dev"
    }
    gold = unique(b.ARCH / "gold.jsonl")
    assert len(panel) == 140 and set(panel) == set(gold) == set(meta)
    g = [gold[k]["diagnosis"] for k in panel]
    assert all(meta[k]["diagnosis"] == y for k, y in zip(panel, g))
    raw = {
        "base": b.ARCH / "base.jsonl",
        "joint": b.ROOT / "official01/result/pred.jsonl",
    }
    for t in tags:
        checked(ROOT / t)
        raw[t] = ROOT / t / "result/pred.jsonl"
    groups = sorted(set(v["q"] for v in meta.values()))
    assert len(groups) == 92
    ix = [groups.index(meta[k]["q"]) for k in panel]
    rng = np.random.default_rng(42)
    w = np.vstack(
        [
            np.ones(140),
            rng.multinomial(len(groups), [1 / len(groups)] * len(groups), size=10000)[
                :, ix
            ],
        ]
    )
    measures, arrays, outcomes, deltas = {}, {}, {}, {}
    for name, f in raw.items():
        x = unique(f)
        assert set(x) == set(panel)
        p = outcomes[name] = [x[k]["diagnosis"] for k in panel]
        m = metric(g, p)
        z = arrays[name] = stats(g, p, w)
        assert (
            abs(m["official_set_f1"] - z["macro"][0]) < 1e-12
            and abs(m["fixed_four"] - z["four"][0]) < 1e-12
        )
        for ref in list(arrays)[:-1]:
            delta = {}
            for col in z:
                diff = z[col] - arrays[ref][col]
                delta[col] = dict(
                    change=diff[0], ci=np.quantile(diff[1:], [0.025, 0.975]).tolist()
                )
            delta["changed"] = sum(a != h for a, h in zip(outcomes[ref], p))
            delta["correct"] = dict(
                Counter(
                    str(int(a == y)) + str(int(h == y))
                    for a, h, y in zip(outcomes[ref], p, g)
                )
            )
            deltas[name + " minus " + ref] = delta
        opp = [
            (i, j)
            for i in range(140)
            for j in range(i)
            if g[i] != g[j] and ix[i] == ix[j]
        ]
        measures[name] = dict(
            **m,
            hash=b.sha(f),
            false_transfer=sum(
                y != b.LABELS[3] and h == b.LABELS[3] for y, h in zip(g, p)
            ),
            same_item_different_gold=dict(
                pairs=len(opp),
                different=sum(p[i] != p[j] and bool(p[i] and p[j]) for i, j in opp),
                both_correct=sum(p[i] == g[i] and p[j] == g[j] for i, j in opp),
            ),
        )
    with (out / "cases.jsonl").open("x", encoding="utf8") as f:
        for i, k in enumerate(panel):
            b.line(
                f,
                dict(
                    i=meta[k]["i"],
                    key=k,
                    q=meta[k]["q"],
                    gold=g[i],
                    **{l: r[i] for l, r in outcomes.items()},
                ),
            )
    b.save(
        out / "table.json",
        dict(
            api=0,
            groups=len(groups),
            resamples=10000,
            seed=42,
            metrics=measures,
            paired=deltas,
        ),
    )


if __name__ == "__main__":
    tag, *tags = sys.argv[1:]
    out = ROOT / tag
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        compare(out, tags)
        (out / "status").write_text("complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
