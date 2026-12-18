"""Fit binary re-routing models on training students and freeze before reading held labels."""

from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..harness.experiment import data, dump, inputs, lines, root, start, summary
from .context import P, T, encode

prior = root / "harness_paired_20261216_r1"
release = root / "harness_release_20261216_r2/public.jsonl"


def route(base, p, threshold):
    p = np.asarray(p)
    return np.where(np.isin(base, [P, T]), np.where(p >= threshold, T, P), base)


def estimators(x, y, q, fit, test, trace, save=None):
    train = fit[np.isin(y[fit], [P, T])]
    labels = (y[train] == T).astype(int)
    _, i, n = np.unique(q[train], return_counts=True, return_inverse=True)
    for view, v in zip(
        ["question", "history", "both"], [*x, np.column_stack(x)], strict=True
    ):
        scaler = StandardScaler().fit(v[train])
        a = scaler.transform(v[train]).clip(-4, 4)
        b = scaler.transform(v[test]).clip(-4, 4)
        for power in [0, 0.5]:
            key = view + ("_sqrt" if power else "")
            w = n[i].astype(float) ** (-power)
            w *= len(w) / (2 * np.bincount(labels, weights=w)[labels])
            clf = LogisticRegression(C=0.1, max_iter=1000, tol=1e-9).fit(
                a, labels, sample_weight=w
            )
            score = clf.decision_function(a)
            d = w * (expit(score) - labels)
            grad = np.r_[d @ a + 10 * clf.coef_[0], sum(d)]
            zero = (w * (0.5 - labels)) @ a
            norm = np.linalg.norm(clf.coef_)
            assert (
                np.max(abs(grad)) / len(labels) < 0.0001
                and norm > 0
                and 0 < clf.n_iter_[0] < 1000
            )
            trace[key] = {
                "rows": len(train),
                "transfer": int(labels.sum()),
                "iterations": int(clf.n_iter_[0]),
                "weight_norm": float(norm),
                "initial_gradient": float(np.linalg.norm(zero)),
                "residual_inf_per_person": float(np.max(abs(grad)) / len(labels)),
            }
            if save is not None:
                save[key] = (scaler, clf)
            yield key, clf.predict_proba(b)[:, 1]


def scorecard(y, z):
    r = summary(y.tolist(), z.tolist())
    return {
        "correct": r["correct"],
        "macro": r["macro_f1"],
        "transfer": r["classes"][T]["correct"],
        "pred": int(sum(z == T)),
    }


def select(y, base, oof):
    ref = scorecard(y, base)
    table = {"baseline": [dict(ref, threshold=None, eligible=True)]}
    for k, p in oof.items():
        table[k] = []
        for t in np.arange(30, 86, 5) / 100:
            z = scorecard(y, route(base, p, t))
            ok = all(z[c] >= ref[c] for c in ("correct", "transfer"))
            table[k].append(dict(z, threshold=t, eligible=ok))
    picks = {}
    for k, rows in table.items():
        picks[k] = max(rows, key=lambda r: (r["eligible"], r["macro"], r["correct"]))
    best = max(
        picks,
        key=lambda k: (picks[k]["eligible"], picks[k]["macro"], picks[k]["correct"]),
    )
    return {"best": best, "chosen": picks, "table": table}


def run(out):
    assert __debug__
    R, raw = inputs()
    y = np.array([data.assistant_target(p)["diagnosis"] for p in raw[:420]])
    q = np.array([r["qid"] for r in R])
    old = data.read_jsonl(prior / "oof420.jsonl")
    fixed = data.read_jsonl(release)
    assert [x["id"] for x in old + fixed] == [r["id"] for r in R]
    assert [r["gold"] for r in old] == y.tolist()
    base = np.array([r["base0"] for r in old])
    deploy = np.array([r["prediction"] for r in fixed])
    assert deploy.tolist() == [
        r["prefix_candidate"]
        if r["prefix_candidate"] == r["strict_candidate"]
        else r["baseline"]
        for r in fixed
    ]
    folds = data.read_json(prior / "selection420.json")["folds"]
    assert sorted(i for a, b in folds for i in b) == list(range(420))
    paths = [
        Path(__file__),
        Path(__file__).with_name("context.py"),
        release,
        prior / "selection420.json",
        prior / "oof420.jsonl",
    ]
    dump(
        out / "config.json",
        {
            "files": {str(p): data.digest(p) for p in paths},
            "ids": [r["id"] for r in R],
            "folds": folds,
            "seed": 42,
            "judge": 0,
            "spans": [420, 140, 140],
            "C": 0.1,
        },
    )
    for a, b in [
        *folds,
        (range(420), range(420, 700)),
        (range(420, 560), range(560, 700)),
    ]:
        assert set(a).isdisjoint(b) and set(q[list(a)]).isdisjoint(q[list(b)])
        assert not any(data.overlaps([raw[i] for i in a], [raw[i] for i in b]).values())
    x = [np.stack(z) for z in zip(*(encode(row) for row in raw), strict=True)]
    assert all(np.isfinite(a).all() for a in x)
    np.savez_compressed(out / "features.npz", question=x[0], history=x[1])
    oof = {}
    traces = {}
    for j, (a, b) in enumerate(folds):
        assert sorted(a + b) == list(range(420))
        t = traces[str(j)] = {}
        for name, p in estimators(x, y, q, np.array(a), np.array(b), t):
            oof.setdefault(name, np.empty(420))[b] = p
    cfg = select(y, base, oof)
    cfg["features"] = [a.shape for a in x]
    print(cfg["best"], cfg["chosen"])
    dump(out / "selection.json", cfg)

    def rows(begin, init, values):
        for i, oldpred in enumerate(init):
            prob = {k: float(p[i]) for k, p in values.items()}
            pick = {
                k: str(route(oldpred, p, cfg["chosen"][k]["threshold"]))
                for k, p in prob.items()
            }
            pick["baseline"] = oldpred
            yield {
                "id": R[i + begin]["id"],
                "qid": q[i + begin],
                "old": oldpred,
                "probs": prob,
                "arms": pick,
                "selected": pick[cfg["best"]],
            }

    lines(
        out / "oof.jsonl",
        [dict(r, gold=y[i]) for i, r in enumerate(rows(0, base, oof))],
    )
    save = {}
    pred = dict(
        estimators(
            x,
            y,
            q,
            np.arange(420),
            np.arange(420, 700),
            traces.setdefault("final", {}),
            save,
        )
    )
    joblib.dump(save, out / "models.joblib")
    dump(out / "optimization.json", traces)
    lines(out / "blind.jsonl", rows(420, deploy, pred))
    dump(
        out / "freeze.json",
        {p.name: data.digest(p) for p in out.iterdir() if p.is_file()},
    )


if __name__ == "__main__":
    start(run)
