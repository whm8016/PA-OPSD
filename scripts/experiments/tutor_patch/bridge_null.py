"""Recompute 500 sign-reversed trainings with identical draws on natural responses."""

from pathlib import Path
from itertools import product
import sys, numpy as np
from sklearn.feature_extraction import DictVectorizer
from .contrast import (
    items,
    featurize,
    optimize,
    rows,
    load,
    dump,
    write,
    digest,
    H,
    interval,
)
from .transfer import ends


def run(out):
    out.mkdir()
    root = out.parent
    src = H.parent / "plan_bridge_20261216_r1"
    for k, h in load(root / "bridge01/inputs.json").items():
        assert digest(Path(k)) == h
    tr = items()
    feats = [featurize(b, x["e"], "rich") for _, x, y, z in tr for b in (x, y, z, y)]
    v = DictVectorizer()
    X = v.fit_transform(feats)
    D = X[::2] - X[1::2]
    wts = np.full(D.shape[0], 0.5)
    keys = ["blankjoint", "blanksft", "joint314", "sft314"]
    drafts = [rows(src / k / "responses.jsonl") for k in keys]
    for a, b in [(0, 1), (2, 3)]:
        assert all(
            x["prompt"] == y["prompt"]
            for x, y in zip(drafts[a], drafts[b], strict=True)
        )
    dev = rows(H / "pack02/all.jsonl")[:140]
    labels = load(src / "final_math01/labels.json")
    spans = []
    offsets = []
    maps = {m: [] for m in ("all", "same", "cross")}
    qs = {m: [] for m in maps}
    for j, r in enumerate(labels):
        a = r["i"]
        for t in drafts:
            s = t[a]["content"]
            y = dict(stem=dev[a]["stem"], t=s, ends=ends(s))
            offsets.append(len(spans))
            spans.extend(featurize(y, u + 1, "rich") for u in range(len(y["ends"])))
        e, p = (
            [k for k, m in enumerate(keys) if r["arms"][m]["label"] == c]
            for c in ("E", "P")
        )
        for m in maps:
            pairs = [
                (4 * j + i, 4 * j + k)
                for i, k in product(e, p)
                if m == "all" or ((i // 2 == k // 2) == (m == "same"))
            ]
            if pairs:
                maps[m].append(pairs)
                qs[m].append(r["q"])
    Z = v.transform(spans)

    def measure(risk, pairs):
        return [
            np.mean([0.5 + 0.5 * np.sign(risk[i] - risk[k]) for i, k in group])
            for group in pairs
        ]

    stats = []
    preds = rows(root / "bridge01/predictions.jsonl")
    for a in rows(root / "null01/runs.jsonl"):
        signs = np.array([1.0 if ch == "+" else -1.0 for ch in a["signs"]])
        coef, log = optimize(D.multiply(signs.repeat(2)[:, None]).tocsr(), wts)
        risk = np.round(np.maximum.reduceat(Z @ coef, offsets), 10)
        if not stats:
            assert (
                np.max(abs(risk - np.array([p["risks"]["rich_both"] for p in preds])))
                < 1e-8
            )
            observed = risk
        stats.append({m: float(np.mean(measure(risk, a))) for m, a in maps.items()})
    vs = {}
    for m, a in maps.items():
        x = np.array([r[m] for r in stats])
        d = measure(observed, a)
        other = {}
        for key in ["len_both", "live", "fixed", "rich_wording", "short", "long"]:
            y = measure(np.round([r["risks"][key] for r in preds], 10), a)
            other[key] = interval(qs[m], np.subtract(d, y))
        vs[m] = dict(
            metric=interval(qs[m], d),
            comparisons=other,
            p=float(np.mean(x >= x[0])),
            permuted=np.quantile(x[1:], [0.025, 0.5, 0.975]).tolist(),
            pairs=sum(map(len, a)),
        )
        print(m, vs[m]["metric"], vs[m]["p"], vs[m]["pairs"])
    dump(out / "metrics.json", vs)
    write(out / "runs.jsonl", stats)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
