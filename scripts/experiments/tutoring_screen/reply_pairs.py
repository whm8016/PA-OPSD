"""Rank a released reply against a matched alternative using only public dialogue."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from scripts.experiments.tutoring_screen.run import lines, load, sha


def reply_bank(name, inputs):
    if name == "socrateach":
        for row in lines(inputs[0]):
            if "_train_" in row["id"]:
                yield (
                    row["id"],
                    row["response"],
                    json.dumps(row["history"], ensure_ascii=False),
                )
    elif name == "mathdial":
        for path in inputs:
            for row in lines(path):
                yield row["id"], row["reply"], row["qid"]
    else:
        for path in inputs[1:]:
            for n, row in enumerate(json.loads(path.read_text(encoding="utf8"))):
                key = f"{path.stem}/{n}/{row['c_id']}"
                reply = " ".join(t["text"] for t in row["c_r_"])
                yield key, reply, row["lesson_topic"]


def main(out, dataset):
    out.mkdir(parents=True, exist_ok=False)
    train, dev, _, inputs = load(dataset)
    answers = {}
    histories = defaultdict(list)
    dev_ids = {row[0] for row in dev}
    for row_id, reply, group in reply_bank(dataset, inputs):
        answers[row_id] = reply.strip()
        if row_id in dev_ids:
            histories[group].append(row_id)
    meta = {r[0]: r for r in dev}
    pairs = []
    for ids in histories.values():
        for key in ids:
            candidates = [
                i
                for i in ids
                if meta[i][-1] != meta[key][-1]
                and (dataset != "bridge" or meta[i][1] != meta[key][1])
                and (dataset != "mathdial" or i.split(".")[0] != key.split(".")[0])
                and answers[i]
                and answers[key]
                and answers[i].casefold() != answers[key].casefold()
                and meta[i][3].strip().casefold() != meta[key][3].strip().casefold()
            ]
            if candidates:
                pairs.append(
                    (key, min(candidates, key=lambda i: sha((key + "|" + i).encode())))
                )
    vector = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\w+|[^\w\s]"
    )
    vector.fit(answers[r[0]] for r in train)
    actual = vector.transform(answers[k] for k, _ in pairs)
    alternate = vector.transform(answers[k] for _, k in pairs)
    diff = actual - alternate
    margins = {}
    for name, col in [("full", 2), ("last", 3)]:
        query = vector.transform(meta[k][col] for k, _ in pairs)
        margins[name] = np.asarray(diff.multiply(query).sum(axis=1)).ravel()
    margins["both"] = (margins["full"] + margins["last"]) / 2
    previous = vector.transform(meta[k][2].removesuffix(meta[k][3]) for k, _ in pairs)
    prior_margin = np.asarray(diff.multiply(previous).sum(axis=1)).ravel()
    margins["contrast"] = margins["last"] - 0.5 * prior_margin
    groups, inv = np.unique([meta[k][1] for k, _ in pairs], return_inverse=True)
    rng = np.random.default_rng(20261211)
    draws = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=2000)
    boot, results = {}, {}
    for name, m in margins.items():
        win = m > 1e-12
        tie = np.abs(m) <= 1e-12
        scores = win.astype(float) + tie * 0.5
        boot[name] = (
            100
            * (draws @ np.bincount(inv, weights=scores))
            / (draws @ np.bincount(inv))
        )
        results[name] = {
            "wins": int(win.sum()),
            "ties": int(tie.sum()),
            "score": 100 * scores.mean(),
        }
    with (out / "pairs.jsonl").open("w", encoding="utf8") as log:
        for n, (key, alt) in enumerate(pairs):
            print(
                json.dumps(
                    {
                        "id": key,
                        "alternative": alt,
                        "qid": meta[key][1],
                        "margins": {k: float(v[n]) for k, v in margins.items()},
                    }
                ),
                file=log,
            )
    payload = {
        "dataset": dataset,
        "sources": {str(p): sha(p.read_bytes()) for p in inputs},
        "train_rows": len(train),
        "dev_rows": len(dev),
        "eligible": len(pairs),
        "questions": len(groups),
        "methods": results,
        "paired_ci": {
            k: np.percentile(boot[k] - boot["full"], [2.5, 97.5]).tolist()
            for k in ["last", "both"]
        },
        "contrast_minus_last_ci": np.percentile(
            boot["contrast"] - boot["last"], [2.5, 97.5]
        ).tolist(),
    }
    (out / "scores.json").write_text(json.dumps(payload, indent=2), encoding="utf8")
    print(json.dumps(payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--dataset", choices=["mathdial", "bridge", "socrateach"], default="socrateach"
    )
    args = parser.parse_args()
    main(args.out, args.dataset)
