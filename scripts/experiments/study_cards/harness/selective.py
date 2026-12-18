"""Correction by agreement across nested information sets, protecting rare transfer."""

import joblib
import numpy as np

from .experiment import (
    data,
    dump,
    evaluate,
    inputs,
    lines,
    packet,
    packet_dir,
    root,
    start,
    summary,
)
from .learn import choices, gate, variables

parent = root / "harness_choice_20261216_r1"
T = "Transfer Deficit"


def views(p):
    return {
        v: np.mean([z for k, z in p.items() if k.startswith(v + "_")], axis=0)
        for v in ("core", "text", "contrast")
    }


def correct(old, core, p, labels, margin, names, protect=True):
    """Require unanimous predictions and a minimum probability difference in each view."""
    a = views(p)
    new = gate(a[names[0]], core, labels, 1.0)
    keep = np.ones(len(new), bool)
    idx = np.arange(len(new))
    strength = []
    for n in names:
        keep &= new == gate(a[n], core, labels, 1.0)
        strength.append(
            a[n][idx, np.searchsorted(labels, new)]
            - a[n][idx, np.searchsorted(labels, old)]
        )
    score = np.min(strength, axis=0)
    keep &= score >= margin
    if protect:
        keep &= (old != T) & (new != T)
    return np.where(keep, new, old), score


def run(out):
    R, raw = inputs()
    config = data.read_json(parent / "config.json")
    assert config["public"] == data.digest(
        root / "harness_public_20261216_r1/public.jsonl"
    )
    assert (
        data.digest(packet_dir / "train.jsonl")
        == data.read_json(packet_dir / "manifest.json")["hashes"]["train"]
    )
    orig = data.read_jsonl(packet_dir / "train.jsonl")[:420]
    assert [r["id"] for r in orig] == config["ids"][:420]
    old = np.array([r["prediction"] for r in orig] + [r["prefix"] for r in R[420:]])
    y = np.array([data.assistant_target(p)["diagnosis"] for p in raw[:420]])
    labels = np.unique(y)
    dump(
        out / "config.json",
        {
            "parent": str(parent),
            "ids": config["ids"],
            "labels": labels.tolist(),
            "seed": 42,
            "criterion": "preserve transfer, improve OOF hits and macro, maximize sum; thresholds 0,.05,.1,.2,.3,.4",
        },
    )
    X = [
        variables(r, *packet.tb.cc.unpack({"messages": p["messages"][:2]}))
        for r, p in zip(R, raw, strict=True)
    ]
    core = [x[0] for x in X]
    models = joblib.load(parent / "prefix.joblib")
    mat = np.hstack([np.array(z) for z in zip(*X[420:], strict=True)])
    p = {k: m.predict_proba(mat[:, : m.n_features_in_]) for k, m in models.items()}
    oof = {k: np.zeros((420, 4)) for k in p}
    for q in config["folds"]["folds"]:
        for name, (_, prob) in choices(X, y, q["fit"], q["held"]).items():
            oof[name][q["held"]] = prob
    before = summary(y.tolist(), old[:420].tolist())

    def utility(s):
        return s["accuracy"] + s["macro_f1"]

    best = before
    threshold = 1.1
    grid = {}
    names = ["core", "text", "contrast"]
    for margin in [0, 0.05, 0.1, 0.2, 0.3, 0.4]:
        z, _ = correct(old[:420], core[:420], oof, labels, margin, names)
        s = summary(y.tolist(), z.tolist())
        grid[margin] = s
        if (
            s["correct"] >= before["correct"]
            and s["macro_f1"] >= before["macro_f1"]
            and utility(s) > utility(best)
        ):
            best = s
            threshold = margin
    dump(out / "choice.json", {"old": before, "grid": grid, "threshold": threshold})
    print(
        "OOF",
        before["correct"],
        best["correct"],
        best["macro_f1"],
        threshold,
        flush=True,
    )
    outrows = data.read_jsonl(parent / "blind.jsonl")
    for i, r in enumerate(outrows, 420):
        assert r["id"] == R[i]["id"]
        r["diag"] = {"old": old[i]}
    for key, subset, protect in [
        ("selective", names, True),
        ("no_evidence", names[:2], True),
        ("no_protection", names, False),
        ("text_only", ["text"], True),
        ("contrast_only", ["contrast"], True),
    ]:
        selected, strength = correct(
            old[420:], core[420:], p, labels, threshold, subset, protect
        )
        for r, pred, delta in zip(outrows, selected, strength, strict=True):
            r["diag"][key] = pred
            if key == "selective":
                r["strength"] = float(delta)
    lines(out / "blind.jsonl", outrows)
    for r, g in zip(outrows, data.read_jsonl(parent / "paired.jsonl"), strict=True):
        assert r["id"] == g["id"]
        r.update({k: g[k] for k in ["gold", "reason", "content"]})
    lines(out / "paired.jsonl", outrows)
    results = {
        k: evaluate(v)["diagnosis"]
        for k, v in [("stage", outrows[:140]), ("dev", outrows[140:])]
    }
    dump(out / "summary.json", results)
    for k, m in results.items():
        print(
            k,
            {
                n: (s["correct"], round(s["macro_f1"], 4), s["classes"][T]["correct"])
                for n, s in m.items()
            },
        )


if __name__ == "__main__":
    start(run)
