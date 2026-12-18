"""One sign per original training question for both comparisons. Keep dev untouched."""

import sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from .contrast import (
    items,
    targets,
    featurize,
    optimize,
    H,
    rows,
    load,
    dump,
    digest,
    write,
)


def run(out):
    out.mkdir()
    root = out.parent
    tr = items()
    assert len({x["q"] for _, x, y, z in tr}) == len(tr)
    v = DictVectorizer()
    features = []
    for i, x, y, z in tr:
        for k in (x, y, z, y):
            features.append(featurize(k, x["e"], "rich"))
    X = v.fit_transform(features)
    D = X[::2] - X[1::2]
    wt = np.full(D.shape[0], 0.5)
    dev = {(r["arm"], r["i"]): r for r in targets(root)}
    samples = rows(root / "prep01/plan.jsonl")
    features = []
    starts = []
    for r in samples:
        i = r["i"]
        j = r["e"]
        rr = [dev[m, i] for m in ["joint42", "wording", "fix"]]
        b = [0] + rr[0]["ends"]
        ok = len({len(x["ends"]) for x in rr}) == 1 and any(
            t["l"] < b[j] and t["r"] > b[j - 1] for t in r["spans"]
        )
        starts.append(
            (
                ok,
                j,
                [
                    len(features) + k
                    for k in [
                        0,
                        len(rr[0]["ends"]),
                        len(rr[0]["ends"]) + len(rr[1]["ends"]),
                        sum(len(a["ends"]) for a in rr),
                    ]
                ],
            )
        )
        for x in rr:
            features.extend(featurize(x, k + 1, "rich") for k in range(len(x["ends"])))
    A = v.transform(features)
    raw = []
    gen = np.random.default_rng(1216)
    for trial in range(501):
        s = np.ones(len(tr)) if trial == 0 else gen.choice([1.0, -1.0], size=len(tr))
        M = D.multiply(s.repeat(2)[:, None]).tocsr()
        w, log = optimize(M, wt)
        scores = np.round(A @ w, 10)
        pairs = []
        for ok, j, idx in starts:
            peak = [max(scores[a:b]) for a, b in zip(idx, idx[1:])]
            dd = [0.5 + 0.5 * np.sign(peak[k] - peak[-1]) for k in range(2)]
            if ok:
                dd += [
                    0.5 + 0.5 * np.sign(scores[idx[k] + j - 1] - scores[idx[2] + j - 1])
                    for k in range(2)
                ]
            else:
                dd += [np.nan, np.nan]
            pairs.append(dd)
        raw.append(
            dict(
                t=trial,
                signs="".join("+" if x > 0 else "-" for x in s),
                means=np.nanmean(pairs, axis=0).tolist(),
                log=log,
            )
        )
    results = {}
    base = load(root / "caudit01/results.json")["rich_both"]
    for i, k in enumerate(["original", "wording", "original_local", "wording_local"]):
        y = np.array([x["means"][i] for x in raw])
        assert y[0] == base[k]["mean"]
        results[k] = dict(
            observed=y[0],
            mean=float(np.mean(y[1:])),
            interval=np.quantile(y[1:], [0.025, 0.975]).tolist(),
            p=(int(np.sum(y >= y[0])) / len(y)),
        )
    write(out / "runs.jsonl", raw)
    dump(out / "results.json", results)
    print(results)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
