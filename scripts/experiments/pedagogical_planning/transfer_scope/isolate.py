"""Frozen threshold checks for old-side item exposure and meaning of teacher pair labels."""

from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import go, lines, load, read, sha, write
from .diagnose import fit_group


def pool(e, score, n=700):
    a = np.zeros((n, 12))
    for j in np.unique(e[:, 0].astype(int)):
        sel = e[:, 0] == j
        events = e[sel]
        p = score[sel]
        values = []
        for ok in (1, 0):
            good = events[:, 2] == ok
            best = np.sort(p[good])[-3:]
            values.extend(
                [
                    best.max(initial=0),
                    best.sum() / 3,
                    (p[good] * np.exp(-events[good, 3] / 7)).max(initial=0),
                    p[good].sum() / max(1, good.sum()),
                ]
            )
        a[j] = np.r_[values, np.subtract(values[:4], values[4:])]
    return a


def run(out, folder, *args):
    d = Path(folder)
    prior = d.parent / "d02"
    samples = list(read(prior / "samples.jsonl"))
    labels = list(read(d / "supervision.jsonl"))
    assert [r["id"] for r in samples[:420]] == [r["id"] for r in labels]
    folds = np.array([r["fold"] for r in samples])
    y = np.array([u["d"] for u in labels])
    qfold = {r["qid"]: r["fold"] for r in samples}
    test = {r["qid"] for r in samples[420:]}
    rows = [v for v in read(d / "pairs.jsonl") if v["review"] != "暂停"]
    z = np.array([v["features"] for v in rows])
    t = np.array([int(v["review"] in ["同构", "变式"]) for v in rows])
    pf = np.array([qfold[v["current"]] for v in rows])
    assert min(pf) >= 0
    prev = np.array([qfold.get(v["old"], -2) for v in rows])
    e = np.load(d / "public.npz")["events"]
    ef = folds[e[:, 0].astype(int)]
    info = {}
    preds = list(read(prior / "predictions.jsonl"))
    lines(out / "samples.jsonl", samples)
    features = {k: v for k, v in np.load(d / "public.npz").items() if k != "events"}
    result = [{"id": r["id"], "diagnosis": {}} for r in preds]
    assert all(
        load(prior / "selection.json")[v + "_calibrated"]["threshold"] == -0.4
        for v in ["prefix", "strict"]
    )
    oofs = []
    for mode in [
        "replay",
        "isolate",
        "shuffle42",
        "shuffle137",
        "shuffle2026",
        "shuffle73",
        "shuffle317",
    ]:
        oo = np.zeros(len(rows))
        score = np.zeros(len(e))
        held = []
        train_size = []
        for f in range(5):
            take = pf != f
            if mode == "isolate":
                take &= (prev != -1) & (prev != f)
            train_size.append(int(take.sum()))
            outcome = t[take].copy()
            if mode.startswith("shuffle"):
                # Within-current-task permutation retains task and prevalence.
                rng = np.random.default_rng(int(mode[7:]))
                names = np.array([r["current"] for r in rows])[take]
                for q in sorted(set(names)):
                    m = names == q
                    outcome[m] = rng.permutation(outcome[m])
            model = ExtraTreesClassifier(
                n_estimators=128, min_samples_leaf=5, random_state=42
            ).fit(z[take], outcome)
            oo[pf == f] = model.predict_proba(z[pf == f])[:, 1]
            score[ef == f] = model.predict_proba(e[ef == f, 4:])[:, 1]
            held.append(model.predict_proba(e[ef == -1, 4:])[:, 1])
        score[ef == -1] = np.mean(held, axis=0)
        rv = pool(e, score)
        info[mode] = {
            "auc": float(roc_auc_score(t, oo)),
            "ap": float(average_precision_score(t, oo)),
            "n": train_size,
        }
        oofs.append(oo)
        for view in ["prefix", "strict"]:
            base, raw = fit_group(
                features, np.arange(420), np.arange(420, 700), y, rv, view, {}
            )
            a = base["with_table"]
            pred = np.where(a < 2, a, 2 + (raw["margin_with_table"] > -0.4).astype(int))
            for k, (r, p) in enumerate(zip(result, preds, strict=True)):
                if mode == "replay":
                    assert p["diagnosis"][view + "_calibrated"] == pred[k]
                    assert (
                        abs(
                            p["margin"][view + "_with_table"]
                            - raw["margin_with_table"][k]
                        )
                        < 1e-7
                    )
                r["diagnosis"][view + "_" + mode] = int(pred[k])
        print(mode, info[mode], flush=True)
    lines(out / "predictions.jsonl", result)
    np.save(out / "oof.npy", np.array(oofs))
    write(
        out / "receipt.json",
        {
            "digest": sha(out / "predictions.jsonl"),
            "inputs": sha(d / "pairs.jsonl"),
            "overlap": len({v["old"] for v in rows} & test),
            "removed": int((prev == -1).sum()),
            "models": info,
        },
    )


if __name__ == "__main__":
    go(run)
