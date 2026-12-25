"""Distinguish loss of sample size from old-side exclusion. No extra classifier tuning."""

from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .common import go, lines, read, sha, write
from .diagnose import fit_group
from .isolate import pool


def reduce_rows(indices, remove, t, seed):
    keep = indices.copy()
    for outcome in (0, 1):
        eligible = np.flatnonzero(indices & (t == outcome))
        size = np.count_nonzero(remove & (t == outcome))
        chosen = np.random.default_rng(seed + outcome * 999).choice(
            eligible, size=size, replace=False
        )
        keep[chosen] = False
    assert np.array_equal(np.bincount(t[keep]), np.bincount(t[indices & ~remove]))
    return keep


def run(out, folder):
    p = Path(folder)
    data = p / "data01"
    prior = p / "d02"
    samples = list(read(prior / "samples.jsonl"))
    lines(out / "samples.jsonl", samples)
    folds = np.array([v["fold"] for v in samples])
    qfold = {v["qid"]: v["fold"] for v in samples}
    labels = list(read(data / "supervision.jsonl"))
    y = np.array([u["d"] for u in labels])
    rows = [v for v in read(data / "pairs.jsonl") if v["review"] != "暂停"]
    z = np.array([v["features"] for v in rows])
    t = np.array([int(v["review"] in ["同构", "变式"]) for v in rows])
    pf = np.array([qfold[v["current"]] for v in rows])
    prev = np.array([qfold.get(v["old"], -2) for v in rows])
    df = np.load(data / "public.npz")
    feat = {k: v for k, v in df.items() if k != "events"}
    e = df["events"]
    ef = folds[e[:, 0].astype(int)]
    frozen = list(read(p / "isolate01/predictions.jsonl"))
    masks = {}
    result = [{"id": r["id"], "diagnosis": {}} for r in samples[420:]]
    for name in ["replay", "isolate", "external_only"] + [
        f"matched{seed}" for seed in range(10)
    ]:
        score = np.zeros(len(e))
        held = []
        masks[name] = []
        for f in range(5):
            indices = pf != f
            remove = indices & ((prev == -1) | (prev == f))
            if name == "replay":
                keep = indices
            elif name == "external_only":
                keep = indices & (prev != -1)
            elif name == "isolate":
                keep = indices & ~remove
            else:
                keep = reduce_rows(indices, remove, t, 100 * int(name[7:]) + f)
            masks[name].append(np.flatnonzero(keep).tolist())
            model = ExtraTreesClassifier(
                n_estimators=128, min_samples_leaf=5, random_state=42
            ).fit(z[keep], t[keep])
            val = ef == f
            score[val] = model.predict_proba(e[val, 4:])[:, 1]
            held.append(model.predict_proba(e[ef == -1, 4:])[:, 1])
        score[ef == -1] = np.mean(held, axis=0)
        rv = pool(e, score)
        for view in ["prefix", "strict"]:
            base, raw = fit_group(
                feat, np.arange(420), np.arange(420, 700), y, rv, view, {}
            )
            a = base["with_table"]
            pred = np.where(a < 2, a, 2 + (raw["margin_with_table"] > -0.4).astype(int))
            for r, b, v in zip(result, frozen, pred, strict=True):
                assert r["id"] == b["id"]
                key = view + "_" + name
                if key in b["diagnosis"]:
                    assert b["diagnosis"][key] == v
                r["diagnosis"][key] = int(v)
        print(name, flush=True)
    lines(out / "predictions.jsonl", result)
    write(out / "masks.json", masks)
    write(
        out / "receipt.json",
        {
            "digest": sha(out / "predictions.jsonl"),
            "source": sha(data / "pairs.jsonl"),
            "seed": 42,
            "matching": "per fold count and both class totals, 10 draws",
        },
    )


if __name__ == "__main__":
    go(run)
