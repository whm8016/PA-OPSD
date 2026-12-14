"""Offline paired action scoring. All declared cases contribute to the denominator."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import MOVES, SEED, read_jsonl, save


def metrics(matrix):
    hits = np.diagonal(matrix[..., :4], axis1=-2, axis2=-1)
    support = matrix.sum(-1)
    predicted = matrix[..., :4].sum(-2)
    return (2 * hits / np.maximum(support + predicted, 1)).mean(-1) * 100


def load_run(folder, truth, truth_hash):
    start = json.loads((folder / "start.json").read_text(encoding="utf8"))
    if start["data_sha256"] != truth_hash:
        raise ValueError("ground truth hash differs from inference input")
    if start["ids"] != [r["id"] for r in truth]:
        raise ValueError(f"{folder} sample list differs")
    records = read_jsonl(folder / "rows.jsonl")
    index = {r["id"]: r for r in records}
    if len(index) != len(records) or index.keys() - set(start["ids"]):
        raise ValueError("unexpected predictions")
    if any(
        r["id"] in index
        and (r["qid"], r["move"]) != (index[r["id"]]["qid"], index[r["id"]]["gold"])
        for r in truth
    ):
        raise ValueError("prediction metadata mismatch")
    return index


def summarize(truth, index, condition):
    qids = {q: n for n, q in enumerate(sorted({r["qid"] for r in truth}))}
    matrix = np.zeros((len(qids), 4, 5), dtype=int)
    correct, gold_probs = [], []
    for row in truth:
        item = index.get(row["id"], {})
        probs = item.get(condition)
        pred = item.get("pred") if condition == "probabilities" else None
        if probs is not None:
            if (
                len(probs) != 4
                or not np.isfinite(probs).all()
                or min(probs) < 0
                or max(probs) > 1
                or not np.isclose(sum(probs), 1, atol=1e-5)
            ):
                raise ValueError("invalid probability vector")
            computed = MOVES[int(np.argmax(probs))]
            if pred is not None and pred != computed:
                raise ValueError("logged action contradicts distribution")
            pred = computed
        gold = MOVES.index(row["move"])
        matrix[qids[row["qid"]], gold, MOVES.index(pred) if pred in MOVES else 4] += 1
        gold_probs.append(probs[gold] if probs else 0)
        correct.append(pred == row["move"])
    counts = matrix.sum(0)
    report = {
        "n": len(truth),
        "macro_f1": float(metrics(counts)),
        "correct": sum(correct),
        "mean_gold_probability": float(np.mean(gold_probs)),
        "confusion": counts.tolist(),
        "support": counts.sum(1).tolist(),
        "recall": (np.diag(counts) / np.maximum(counts.sum(1), 1)).tolist(),
        "invalid": int(counts[:, 4].sum()),
    }
    return report, matrix, np.array(correct)


def compare(a, b):
    _, ma, ca = a
    _, mb, cb = b
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(20):
        sample = rng.integers(len(ma), size=(100, len(ma)))
        diffs.extend(metrics(ma[sample].sum(1)) - metrics(mb[sample].sum(1)))
    return {
        "delta": float(metrics(ma.sum(0)) - metrics(mb.sum(0))),
        "ci95": np.percentile(diffs, [2.5, 97.5]).tolist(),
        "fixed": int((ca & ~cb).sum()),
        "broken": int((~ca & cb).sum()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--subset", type=Path, help="JSON array of prespecified case IDs")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    truth = read_jsonl(a.truth)[: a.limit]
    truth_hash = hashlib.sha256(a.truth.read_bytes()).hexdigest()
    idx = load_run(a.run, truth, truth_hash)
    baseline_idx = load_run(a.baseline, truth, truth_hash) if a.baseline else None
    if a.subset:
        selected = json.loads(a.subset.read_text(encoding="utf8"))
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("subset must be a nonempty set of distinct IDs")
        truth = [r for r in truth if r["id"] in set(selected)]
        if len(truth) != len(selected):
            raise ValueError("subset is not included in this run")
    current = summarize(truth, idx, "probabilities")
    report = {"public": current[0], "classes": list(MOVES), "semantic_calls": 0}
    if a.probe:
        right, wrong = [summarize(truth, idx, c) for c in ("correct", "wrong")]
        report.update(
            correct=right[0],
            wrong=wrong[0],
            correct_minus_public=compare(right, current),
            correct_minus_wrong=compare(right, wrong),
        )
    if baseline_idx is not None:
        baseline = summarize(truth, baseline_idx, "probabilities")
        report.update(baseline=baseline[0], paired=compare(current, baseline))
    if a.out.exists():
        raise FileExistsError(a.out)
    save(a.out, report)


if __name__ == "__main__":
    main()
