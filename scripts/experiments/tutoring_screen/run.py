"""Screen public tutoring prefixes with fixed lexical retrieval and linear controls."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def load(name):
    inputs = []
    train, dev = [], []
    if name == "mathdial":
        for split, dest in [("train", train), ("dev", dev)]:
            path = Path("outputs/mathdial_opd/prep_20261211_r2") / (split + ".jsonl")
            inputs.append(path)
            for r in lines(path):
                last = r["history"].rsplit("Student: ", 1)[1]
                dest.append(
                    (
                        r["id"],
                        r["qid"],
                        r["question"] + " " + r["mistake"] + " " + r["history"],
                        last,
                        r["move"],
                    )
                )
    elif name == "bridge":
        from runpy import run_path

        schema = Path("data/bridge/repo/scripts/constants.py")
        inputs.append(schema)
        labels = run_path(str(schema))["STRATEGIES_N2V"]
        for split, dest in [("train", train), ("validation", dev)]:
            path = Path("data/bridge/repo/dataset") / (split + ".json")
            inputs.append(path)
            for index, r in enumerate(json.loads(path.read_text(encoding="utf8"))):
                last = r["c_h"][-1]
                assert last["user"] == "student"
                full = r["lesson_topic"] + " " + " ".join(t["text"] for t in r["c_h"])
                label = r["z_what"] if r["z_what"] in labels else "other"
                dest.append(
                    (
                        f"{split}/{index}/{r['c_id']}",
                        r["c_id"].split("_")[0],
                        full,
                        last["text"],
                        label,
                    )
                )
    else:
        path = Path("data/socrateach/single/SocraTeach_single.jsonl")
        inputs.append(path)
        for r in lines(path):
            if "_train_" not in r["id"]:
                continue
            system, first = r["history"][0]
            question = re.findall(r"\[Problem\](.*?)\[Answer\]", system, re.DOTALL)[
                -1
            ].strip()
            # The first [Problem] is in the instruction; take only the actual question.
            question = question.rsplit("[Problem]", 1)[-1].strip()
            group = sha(" ".join(question.lower().split()).encode())
            dest = dev if int(group[:8], 16) % 5 == 0 else train
            history = " ".join(s for pair in r["history"][1:] for s in pair)
            full = " ".join([question, first, history, r["prompt"]])
            dest.append((r["id"], group, full, r["prompt"], r["student_type"]))
    groups = {r[1] for r in dev}
    texts = {" ".join(r[2].lower().split()) for r in dev}
    kept = [
        r
        for r in train
        if r[1] not in groups and " ".join(r[2].lower().split()) not in texts
    ]
    assert len({r[0] for r in kept + dev}) == len(kept) + len(dev)
    kept.sort(key=lambda r: sha(r[0].encode()))
    return kept, dev, len(train) - len(kept), inputs


def features(train, dev, field):
    encoder = TfidfVectorizer(
        ngram_range=(1, 2),
        token_pattern=r"(?u)\w+|[^\w\s]",
        sublinear_tf=True,
        dtype=np.float32,
    )
    return encoder.fit_transform([r[field] for r in train]), encoder.transform(
        [r[field] for r in dev]
    )


def neighbors(bank, query, labels, nclasses):
    output = []
    for start in range(0, query.shape[0], 32):
        scores = (query[start : start + 32] @ bank.T).toarray()
        for row in scores:
            idx = np.argsort(-row, kind="stable")[:15]
            votes = np.bincount(labels[idx], weights=row[idx], minlength=nclasses)
            if votes.sum() == 0:
                votes = np.bincount(labels, minlength=nclasses)
            output.append(votes.argmax())
    return output


def f1(cm, use):
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    return (200 * diag / np.maximum(1, cm.sum(axis=-1) + cm.sum(axis=-2)))[
        ..., use
    ].mean(axis=-1)


def run(name, out):
    train, dev, removed, inputs = load(name)
    cats = sorted({r[4] for r in train + dev})
    y = np.array([cats.index(r[4]) for r in train])
    truth = np.array([cats.index(r[4]) for r in dev])
    views = {k: features(train, dev, col) for k, col in [("full", 2), ("last", 3)]}
    views["both"] = tuple(
        normalize(hstack(pair).tocsr()) for pair in zip(views["full"], views["last"])
    )
    preds = {"majority": np.full(len(dev), np.bincount(y).argmax())}
    for view, (bank, query) in views.items():
        preds["retrieval_" + view] = neighbors(bank, query, y, len(cats))
        model = LogisticRegression(
            C=1, class_weight="balanced", max_iter=500, random_state=20261211
        )
        preds["linear_" + view] = model.fit(bank, y).predict(query)
    groups, inv = np.unique([r[1] for r in dev], return_inverse=True)
    rng = np.random.default_rng(20261211)
    draws = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=2000)
    use = np.bincount(truth, minlength=len(cats)) > 0
    result, boots = {}, {}
    for key, pred in preds.items():
        cells = np.zeros((len(groups), len(cats), len(cats)), dtype=int)
        np.add.at(cells, (inv, truth, pred), 1)
        cm = cells.sum(axis=0)
        result[key] = {
            "f1": float(f1(cm, use)),
            "hits": int(cm.trace()),
            "matrix": cm.tolist(),
        }
        boots[key] = f1(
            (draws @ cells.reshape(len(groups), -1)).reshape(-1, len(cats), len(cats)),
            use,
        )
    intervals = {}
    for method in ["retrieval", "linear"]:
        key = method + "_both"
        for comparator in ["full", "last"]:
            ref = method + "_" + comparator
            intervals[key + "-" + ref] = np.percentile(
                boots[key] - boots[ref], [2.5, 97.5]
            ).tolist()
    folder = out / name
    folder.mkdir()
    (folder / "train_ids.json").write_text(
        json.dumps([(r[0], r[1]) for r in train]), encoding="utf8"
    )
    with (folder / "predictions.jsonl").open("w", encoding="utf8") as log:
        for i, r in enumerate(dev):
            print(
                json.dumps(
                    {
                        "id": r[0],
                        "group": r[1],
                        "gold": r[4],
                        "predictions": {k: cats[v[i]] for k, v in preds.items()},
                    }
                ),
                file=log,
            )
    return {
        "train": len(train),
        "dev": len(dev),
        "groups": len(groups),
        "removed": removed,
        "labels": cats,
        "support": dict(Counter(r[4] for r in dev)),
        "inputs": {str(p): sha(p.read_bytes()) for p in inputs},
        "methods": result,
        "paired_ci": intervals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for dataset in ["mathdial", "bridge", "socrateach"]:
        results[dataset] = run(dataset, out)
        (out / "scores.json").write_text(json.dumps(results, indent=2), encoding="utf8")
        print(
            dataset,
            {k: round(v["f1"], 2) for k, v in results[dataset]["methods"].items()},
            flush=True,
        )
