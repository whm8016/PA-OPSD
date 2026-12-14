"""Recompute stored predictions, observed updates and local loss derivatives on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.metrics import f1_score

from . import run


def verify(folder):
    rows, labels, parts, pub, privileged, y, manifest, _, _ = run.collect()
    assert json.loads((folder / "manifest.json").read_bytes()) == manifest
    anchor = np.load(folder / "anchor_teacher.npy")
    assert np.all(pub[:, run.DIM : 2 * run.DIM].getnnz(axis=1) == 0)
    teacher_sha = run.weight_hash(anchor)
    ids = {r[0]: i for i, r in enumerate(rows)}
    summaries = json.loads((folder / "summary.json").read_bytes())
    errors = []
    for seed in run.SEEDS:
        location = folder / str(seed)
        score = summaries[str(seed)]
        assert score["teacher_before"] == score["teacher_after"] == teacher_sha
        updates = [
            json.loads(line)
            for line in (location / "updates.jsonl").read_text().splitlines()
        ]
        assert len(updates) == 4 * len(parts["continue"]) == score["steps"]
        disagreement = sum(
            u["C"]["candidates"] != u["D"]["candidates"] for u in updates
        )
        assert disagreement == score["candidates_different"]
        initial = updates[0]
        i = ids[initial["id"]]
        x = pub.getrow(i)
        for name in "BCD":
            w = anchor.copy()
            cols = initial[name]["candidates"]
            cols = None if cols is None else np.array(cols)
            tlog = np.asarray(privileged.getrow(i) @ anchor).ravel()
            _, norm, target = run.train_step(w, x, y[i], tlog, cols)
            np.testing.assert_allclose(target, initial[name]["target"])
            np.testing.assert_allclose(norm, initial[name]["grad_norm"])
            active = np.arange(len(labels)) if cols is None else cols
            logits = np.asarray(x @ anchor).ravel()[active]
            # Probe the intercept coordinate with the largest magnitude gradient.
            k = int(np.argmax(np.abs(softmax(logits) - target)))
            e = np.eye(len(active))[k] * 1e-5

            def ce(z, target):
                return logsumexp(z) - target @ z

            finite = (ce(logits + e, target) - ce(logits - e, target)) / (2e-5)
            actual = (anchor[-1, active[k]] - w[-1, active[k]]) / run.LR
            np.testing.assert_allclose(actual, finite, rtol=1e-6, atol=1e-8)
            errors.append(abs(float(actual - finite)))
        dev = parts["dev"]
        saved = [
            json.loads(line)
            for line in (location / "predictions.jsonl").read_text().splitlines()
        ]
        assert [r["id"] for r in saved] == [rows[i][0] for i in dev]
        for name in ("A", "T", "B", "C", "D"):
            w = anchor if name in ("A", "T") else np.load(location / (name + ".npy"))
            feat = privileged if name == "T" else pub
            p = softmax(feat[dev] @ w, axis=1)
            np.testing.assert_allclose(p, [r["probs"][name] for r in saved], atol=1e-13)
            direct = (
                f1_score(
                    y[dev],
                    p.argmax(1),
                    labels=np.unique(y[dev]),
                    average="macro",
                    zero_division=0,
                )
                * 100
            )
            np.testing.assert_allclose(direct, score["metrics"][name]["macro_f1"])
            if name in "BCD":
                np.testing.assert_equal(
                    w[run.DIM : 2 * run.DIM], anchor[run.DIM : 2 * run.DIM]
                )
    return {
        "status": "passed",
        "prediction_distributions": 3 * 5 * len(parts["dev"]),
        "forecast_rows_per_method": len(parts["dev"]),
        "checked_first_step_gradients": len(errors),
        "max_finite_difference_error": max(errors),
        "frozen_sha256": teacher_sha,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.run), indent=2))
