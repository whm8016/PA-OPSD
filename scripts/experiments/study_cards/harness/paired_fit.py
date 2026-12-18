"""Within-item conditional diagnosis. Contrast different students on the same item."""

from itertools import combinations

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .experiment import data, dump, inputs, lines, packet, src, start, summary
from .learn import variables
from .selective import T

router = packet.router


def design(r, p):
    c, h = packet.tb.cc.unpack(p)
    core, txt, e = variables(r, c, h)
    n = np.array([-1 if v is None else v for v in r["hist"]])
    return (
        packet.tb.question_history.stem(p),
        n,
        np.array(core),
        np.array(txt),
        np.array(e),
    )


def features(x, fit):
    text, h, c, t, e = x
    tokenizer = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True
    )
    tokenizer.fit(text[fit])
    words = tokenizer.transform(text)
    scaling = [StandardScaler().fit(v[fit]) for v in (h, c, t, e)]
    a, b, f, d = [s.transform(w) for s, w in zip(scaling, (h, c, t, e), strict=True)]
    base = hstack([words, a, b * 0.3], format="csr")
    return [base, hstack([base, 0.2 * f, 0.15 * d], format="csr")], (tokenizer, scaling)


def fit_pair(X, y, items, fit, extra):
    # The item cancels in the paired residual. Fit both orientations symmetrically.
    labels = np.unique(y[fit])
    rows = []
    for q in np.unique(items[fit]):
        ix = fit[items[fit] == q]
        pairs = [(a, b) for a, b in combinations(ix, 2) if y[a] != y[b]]
        for a, b in pairs:
            wt = len(ix) / max(1, len(pairs) * 2)
            rows.extend([(a, b, wt), (b, a, wt)])
    model = LogisticRegression(C=1.0, max_iter=1200)
    prior = np.array([len(fit) / (4 * np.sum(y[fit] == z)) for z in labels])
    Xtr = X[fit]
    truth = y[fit]
    w = prior[np.searchsorted(labels, truth)]
    if extra:
        from scipy.sparse import vstack

        i, j, weights = zip(*rows)
        Xtr = vstack([Xtr, X[list(i)] - X[list(j)]])
        truth = np.r_[truth, y[list(i)]]
        w = np.r_[w, np.array(weights) * extra]
    model.fit(Xtr, truth, sample_weight=w)
    return model, len(rows)


def readout(tree, core, fallback):
    values = core[:, [0, 1, 6, 3, 4, 5]]
    return router.gated(tree, values, fallback.astype(object), 0.9, "recall_concept")


def trial(x, y, items, fit, test, store=None):
    fit, test = np.array(fit), np.array(test)
    vs, transform = features(x, fit)
    c = x[2]
    tree = router.fit_tree(c[fit][:, [0, 1, 6, 3, 4, 5]], y[fit], 2, 16)
    z = {}
    if store is not None:
        store.update(transform=transform, tree=tree, models={})
    for name, v in zip(["base", "evidence"], vs, strict=True):
        for extra in [0, 0.25, 1.0]:
            if name == "base" and extra:
                continue
            clf, n = fit_pair(v, y, items, fit, extra)
            key = name + str(extra)
            if store is not None:
                store["models"][key] = clf
                store["pairs"] = n
            z[key] = readout(tree, c[test], clf.predict(v[test]))
    return z


def run(out):
    R, raw = inputs()
    X = tuple(
        np.array(a)
        for a in zip(*(design(r, p) for r, p in zip(R, raw, strict=True)), strict=True)
    )
    items = np.array([r["qid"] for r in R])
    y = np.array([data.assistant_target(p)["diagnosis"] for p in raw[:560]])
    dump(
        out / "config.json",
        {
            "ids": [r["id"] for r in R],
            "seed": 42,
            "weights": [0, 0.25, 1.0],
            "criterion": "macro, require no loss on hits or transfer vs base0",
            "arms": [420, 560],
        },
    )
    records = [
        {"id": r["id"], "qid": r["qid"], "diag": {"old": r["prefix"]}} for r in R[560:]
    ]
    for size in (420, 560):
        groups = np.empty(size, int)
        for j, part in enumerate(
            packet.tb.components(
                [
                    dict(data.group_metadata(r), index=i)
                    for i, r in enumerate(raw[:size])
                ]
            )
        ):
            for p in part:
                groups[p["index"]] = j
        folds = packet.tb.grouped(groups, y, np.arange(size), 5)
        preds = {}
        assert sorted(np.concatenate([b for a, b in folds])) == list(range(size))
        for a, b in folds:
            assert not any(
                data.overlaps([raw[i] for i in a], [raw[i] for i in b]).values()
            )
            for n, v in trial(X, y, items, a, b).items():
                preds.setdefault(n, np.empty(size, object))[b] = v
        stats = {n: summary(y[:size].tolist(), p.tolist()) for n, p in preds.items()}
        baseline = stats["base0"]
        best = max(
            [
                k
                for k, s in stats.items()
                if s["correct"] >= baseline["correct"]
                and s["classes"][T]["correct"] >= baseline["classes"][T]["correct"]
            ],
            key=lambda k: stats[k]["macro_f1"],
        )
        store = {}
        answers = trial(X, y, items, np.arange(size), np.arange(560, 700), store)
        joblib.dump(store, out / f"model{size}.joblib")
        dump(
            out / f"selection{size}.json",
            {
                "best": best,
                "pairs": store["pairs"],
                "stats": stats,
                "folds": [(a.tolist(), b.tolist()) for a, b in folds],
            },
        )
        lines(
            out / f"oof{size}.jsonl",
            [
                dict(id=R[i]["id"], gold=y[i], **{n: p[i] for n, p in preds.items()})
                for i in range(size)
            ],
        )
        for n, v in answers.items():
            for r, p in zip(records, v, strict=True):
                r["diag"][str(size) + n] = p
                if n == best:
                    r["diag"][str(size) + "chosen"] = p
        print(
            size,
            best,
            {
                n: (s["correct"], round(s["macro_f1"], 4), s["classes"][T]["correct"])
                for n, s in stats.items()
            },
            flush=True,
        )
    lines(out / "blind.jsonl", records)
    for r, g in zip(records, data.read_jsonl(src / data.DEV_REFERENCES), strict=True):
        assert r["id"] == g["sample_id"]
        r["gold"] = g["target"]["diagnosis"]
    lines(out / "paired.jsonl", records)
    s = {
        k: summary([r["gold"] for r in records], [r["diag"][k] for r in records])
        for k in records[0]["diag"]
    }
    dump(out / "summary.json", s)
    print(
        {
            k: (v["correct"], round(v["macro_f1"], 4), v["classes"][T]["correct"])
            for k, v in s.items()
        }
    )


if __name__ == "__main__":
    start(run)
