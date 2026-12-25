"""Cross-fit relation labels, then fit a four-way learner and an independent P/T head."""

from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..event_readout.score import fscore
from .common import go, lines, read, sha, write


def summarize(y, p):
    cm = confusion_matrix(y, p, labels=[0, 1, 2, 3])
    return {
        "hits": int(cm.trace()),
        "macro": float(fscore(cm)),
        "tp": int(cm[3, 3]),
        "calls": int(cm[:, 3].sum()),
        "cm": cm.tolist(),
    }


def relation_fit(out, d, meta, folds, short):
    rows = [r for r in read(d / "pairs.jsonl") if r["review"] != "暂停"]
    assert len(rows) == 893
    qfold = {r["qid"]: f for r, f in zip(meta, folds, strict=True)}
    z = np.array([r["features"] for r in rows])
    y = np.array([int(r["review"] in ["同构", "变式"]) for r in rows])
    assert y.sum() == 209
    pf = np.array([qfold[r["current"]] for r in rows])
    assert pf.min() >= 0
    ev = np.load(d / "public.npz")["events"]
    if short:
        ev = ev[ev[:, 0] < 420]
    ef = folds[ev[:, 0].astype(int)]
    rel = np.zeros((len(meta), 12))
    held = np.zeros(len(rows))
    modelset = {}
    # For an outer validation fold, no train row may use a relation model fit to that fold.
    cross = {}
    nfold = int(pf.max() + 1)
    for f in range(nfold):
        for g in range(f, nfold):
            take = (pf != f) & (pf != g)
            model = ExtraTreesClassifier(
                n_estimators=12 if short else 128, min_samples_leaf=5, random_state=42
            )
            model.fit(z[take], y[take])
            assert model.feature_importances_.sum() > 0.99
            if f == g:
                held[pf == f] = model.predict_proba(z[pf == f])[:, 1]
            modelset[f, g] = model
    for f in list(range(nfold)) + [-1]:
        score = np.zeros(len(ev))
        for g in range(nfold):
            use = ef == g
            net = modelset[g, g] if f == -1 else modelset[min(f, g), max(f, g)]
            score[use] = net.predict_proba(ev[use, 4:])[:, 1]
        if f == -1 and not short:
            score[ef == -1] = np.mean(
                [
                    modelset[g, g].predict_proba(ev[ef == -1, 4:])[:, 1]
                    for g in range(nfold)
                ],
                axis=0,
            )
        for j in np.unique(ev[:, 0].astype(int)):
            pick = ev[:, 0] == j
            e = ev[pick]
            p = score[pick]
            sub = []
            for ok in [1, 0]:
                take = e[:, 2] == ok
                best = np.sort(p[take])[-3:]
                sub.extend(
                    [
                        best.max(initial=0),
                        best.sum() / 3,
                        (p[take] * np.exp(-e[take, 3] / 7)).max(initial=0),
                        p[take].sum() / max(1, take.sum()),
                    ]
                )
            rel[j] = np.r_[sub, np.subtract(sub[:4], sub[4:])]
        cross[f] = rel.copy()
    joblib.dump(modelset, out / "relations.joblib", compress=3)
    lines(
        out / "relation_oof.jsonl",
        [
            {
                "current": r["current"],
                "old": r["old"],
                "gold": int(a),
                "p": float(b),
                "fold": int(g),
            }
            for r, a, b, g in zip(rows, y, held, pf, strict=True)
        ],
    )
    write(
        out / "relation.json",
        {
            "ap": float(average_precision_score(y, held)),
            "auc": float(roc_auc_score(y, held)),
            "prior": float(y.mean()),
            "eligible": len(rows),
        },
    )
    return cross


def encode(v, fit):
    scale = StandardScaler().fit(v[fit])
    return scale.transform(v).clip(-4, 4), scale


def fit_group(feat, fit, valid, y, rel, view, cache):
    s = feat[view]
    text = feat["text"]
    tf = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True
    ).fit(text[fit])
    word = tf.transform(text)
    emb = feat["sem"].astype(float)
    mu = emb[fit].mean(0)
    emb = emb - mu
    m = np.linalg.norm(emb[fit], axis=1).mean()
    sem = emb / m
    rv, rs = encode(rel, fit)
    shape, ts = encode(feat["shape"], fit)
    fv, fs = encode(s, fit)
    gate = DecisionTreeClassifier(
        max_depth=2, min_samples_leaf=16, random_state=42
    ).fit(s[fit, :6], y[fit])
    n, _, acc, gap = s[valid, :4].T
    recall = (acc > 0.8) & (gap > 4)
    concept = (acc < 0.5) | (n == 0)
    prob = gate.predict_proba(s[valid, :6])
    cl = gate.classes_[prob.argmax(1)]

    def lock(h):
        a = h.copy()
        m = (prob.max(1) >= 0.90) & (cl <= 1)
        a[m] = cl[m]
        a[recall] = 0
        a[concept] = 1
        return a

    cache.update(tf=tf, mu=mu, m=m, rs=rs, ts=ts, fs=fs, gate=gate)
    out = {}
    raw = {}
    for name, cols in [
        ("surface", [word, fv[:, :10] * 0.40, fv[:, 13:] * 0.15]),
        ("semantic", [word, sem, shape * 0.12, fv * 0.24]),
        ("relation", [word, sem, shape * 0.12, fv * 0.24, rv * 0.13]),
    ]:
        mat = hstack(cols, format="csr")
        model = LogisticRegression(alpha=1, class_weight="balanced", max_iter=800).fit(
            mat[fit], y[fit]
        )
        assert np.isfinite(model.coef_).all() and np.linalg.norm(model.coef_) > 0
        logits = model.decision_function(mat[valid])
        raw[name] = logits
        out[name] = lock(logits.argmax(1))
        cache[name] = model
    use = fit[y[fit] >= 2]
    for name, extra in [("plain", []), ("with_table", [rv * 0.085])]:
        mat = hstack(
            [
                word,
                sem,
                shape * 0.10,
                fv[:, [0, 2, 4, 5, 7, 10, 11, 12]] * 0.095,
                *extra,
            ],
            format="csr",
        )
        model = LogisticRegression(alpha=2, class_weight="balanced", max_iter=800).fit(
            mat[use], y[use]
        )
        assert np.linalg.norm(model.coef_) > 0
        raw[name] = model.decision_function(mat[valid])
        cache[name] = model
    joint = (raw["surface"] + raw["semantic"] + raw["relation"]) / 3
    no_table = (raw["surface"] + 2 * raw["semantic"]) / 3
    initial = lock(no_table.argmax(1))
    m0 = no_table[:, 3] - no_table[:, 2] + raw["plain"]
    raw["margin_no_table"] = m0
    out["no_table"] = np.where(initial >= 2, 2 + (m0 > 0).astype(int), initial)
    base = lock(joint.argmax(1))
    out["mean"] = base
    for name in ["plain", "with_table"]:
        # Fine head contributes only to a P/T decision. Never change an R/C decision.
        m = joint[:, 3] - joint[:, 2] + raw[name]
        out[name] = np.where(base >= 2, 2 + (m > 0).astype(int), base)
        raw["margin_" + name] = m
    return out, raw


def run(out, folder, *args):
    short = "short" in args
    d = Path(folder)
    assert (d / "status").read_text() == "complete"
    n = 420 if short else 700
    meta = list(read(d / "samples.jsonl"))[:n]
    staff = list(read(d / "supervision.jsonl"))
    assert [r["id"] for r in meta[:420]] == [r["id"] for r in staff]
    y = np.array([v["d"] for v in staff])
    groups = np.array([v["cluster"] for v in meta])
    assert not {v["qid"] for v in meta[420:]} & {v["qid"] for v in meta[:420]}
    folds = np.full(n, -1, int)
    for k, (tr, va) in enumerate(
        StratifiedGroupKFold(5, shuffle=True, random_state=42).split(y, y, groups[:420])
    ):
        assert set(groups[tr]).isdisjoint(groups[va])
        folds[va] = k
    lines(
        out / "samples.jsonl",
        [
            {"id": r["id"], "qid": r["qid"], "fold": int(f)}
            for r, f in zip(meta, folds, strict=True)
        ],
    )
    rel = relation_fit(out, d, meta, folds, short)
    features = {k: v[:n] for k, v in np.load(d / "public.npz").items() if k != "events"}
    answer = [{"id": v["id"], "diagnosis": {}, "margin": {}} for v in meta]
    study = {}
    for view in ["prefix", "strict"]:
        for f in range(5):
            a = np.flatnonzero((folds >= 0) & (folds != f))
            b = np.flatnonzero(folds == f)
            outp, logits = fit_group(features, a, b, y, rel[f], view, {})
            for k, j in enumerate(b):
                for name, value in outp.items():
                    answer[j]["diagnosis"][view + "_" + name] = int(value[k])
                for name in ["plain", "with_table", "no_table"]:
                    answer[j]["margin"][view + "_" + name] = float(
                        logits["margin_" + name][k]
                    )
        for name in outp:
            key = view + "_" + name
            study[key] = summarize(y, [v["diagnosis"][key] for v in answer[:420]])
        # Estimate a single operating threshold from training OOF. Limit to mean predicted T count near training support.
        key = view + "_with_table"
        base = np.array([v["diagnosis"][key] for v in answer[:420]])
        margin = np.array([v["margin"][key] for v in answer[:420]])

        def variant(threshold, base=base, margin=margin):
            return np.where(base < 2, base, 2 + (margin > threshold).astype(int))

        candidates = {a: summarize(y, variant(a)) for a in [-0.4, -0.2, 0, 0.2, 0.4]}
        optimal = max(
            candidates,
            key=lambda a: (
                candidates[a]["macro"] - abs(candidates[a]["calls"] - 43) / 4200
            ),
        )
        study[view + "_calibrated"] = {"threshold": optimal, "choices": candidates}
        for i, c in enumerate(variant(optimal)):
            answer[i]["diagnosis"][view + "_calibrated"] = int(c)
    write(out / "selection.json", study)
    lines(out / "oof.jsonl", answer[:420])
    if not short:
        for view in ["prefix", "strict"]:
            cache = {}
            pred, logits = fit_group(
                features, np.arange(420), np.arange(420, n), y, rel[-1], view, cache
            )
            joblib.dump(cache, out / (view + ".joblib"), compress=3)
            for j, r in enumerate(answer[420:]):
                for name, v in pred.items():
                    r["diagnosis"][view + "_" + name] = int(v[j])
                for name in ["plain", "with_table", "no_table"]:
                    r["margin"][view + "_" + name] = float(logits["margin_" + name][j])
                a = r["diagnosis"][view + "_no_table"]
                r["diagnosis"][view + "_control"] = (
                    a
                    if a < 2
                    else 2
                    + int(
                        r["margin"][view + "_no_table"]
                        > study[view + "_calibrated"]["threshold"]
                    )
                )
                b = r["diagnosis"][view + "_with_table"]
                r["diagnosis"][view + "_calibrated"] = (
                    b
                    if b < 2
                    else 2
                    + int(
                        r["margin"][view + "_with_table"]
                        > study[view + "_calibrated"]["threshold"]
                    )
                )
        lines(out / "predictions.jsonl", answer[420:])
    write(
        out / "receipt.json",
        {
            "inputs": sha(d / "public.npz"),
            "primary": "prefix_with_table",
            "strict": "strict_with_table",
            "n": n,
            "short": short,
            "digest": sha(out / ("oof.jsonl" if short else "predictions.jsonl")),
        },
    )
    print(
        [(k, v.get("hits"), v.get("tp"), v.get("threshold")) for k, v in study.items()]
    )


if __name__ == "__main__":
    go(run)
