"""Learn whether two training questions call for the same teaching action."""

import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..lesson_rank.features import sim, task
from ..lesson_rank.pack import extract, load, read, sha, write
from .actions import ACTIONS, features, stem, supported


def norm(q):
    return re.sub(r"[\s，。．,。；、！？:：()（）]+", "", stem(q))


def prepare(q):
    s = re.sub(r"\d+(?:\.\d+)?", "#", norm(q))
    tags = features(q)
    return {
        "tags": tuple(tags),
        "chars": [{s[i : i + n] for i in range(len(s) - n + 1)} for n in (1, 2, 3)],
        "size": len(s),
        "image": "question_" in q,
    }


def comparison(a, b):
    left, right = a["tags"], b["tags"]
    same = len(
        list(
            itertools.takewhile(lambda z: z[0] == z[1], zip(left, right, strict=False))
        )
    )
    return [sim(x, y) for x, y in zip(a["chars"], b["chars"], strict=True)] + [
        sim(set(left), set(right)),
        min(4, same) / 4,
        left[-1] == right[-1],
        left[0] == right[0],
        min(a["size"], b["size"]) / max(1, a["size"], b["size"]),
        a["image"] == b["image"],
        1.0,
    ]


def fit(x, y):
    def loss(w):
        z = x @ w
        return float(
            np.mean(np.logaddexp(0, z) - z * y) + 0.5e-4 * w[:-1] @ w[:-1]
        ), x.T @ (expit(z) - y) / len(y) + 1e-4 * np.r_[w[:-1], 0.0]

    w = np.zeros(x.shape[1])
    start, g = loss(w)
    d = g / np.linalg.norm(g)
    assert abs((loss(w + d * 1e-5)[0] - loss(w - d * 1e-5)[0]) / 2e-5 - g @ d) < 1e-7
    sol = minimize(
        loss,
        w,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 300, "gtol": 1e-9, "ftol": 1e-13},
    )
    assert sol.success and np.linalg.norm(sol.jac) < 1e-5 and sol.fun < start
    return sol.x, {
        "start": start,
        "end": float(sol.fun),
        "steps": sol.nit,
        "grad": float(np.linalg.norm(g)),
        "end_grad": float(np.linalg.norm(sol.jac)),
        "update": float(np.linalg.norm(sol.x)),
        "positives": int(y.sum()),
        "pairs": len(y),
    }


def pick(examples, scores):
    # Include unmatched examples as rejections. If tied, use a fixed train order.
    j = int(np.argmax(scores))
    return examples[j]["action"], examples[j]["qid"], float(scores[j])


def predict(q, model):
    query = prepare(q)
    a = model["examples"]
    scores = expit(
        np.array([comparison(query, prepare(z["record"])) for z in a])
        @ model["weights"]
    )
    return pick(a, scores)


def run(p, out, probe):
    assert __debug__ and sha(p / "train.jsonl") == load(p / "manifest.json")["train"]
    out.mkdir()
    train = read(p / "train.jsonl")
    labels = {q: k for k, z in ACTIONS.items() for q in z[0].split()}
    assert len(labels) == sum(len(z[0].split()) for z in ACTIONS.values())
    qs = {}
    for row in train:
        head = task(row["public"])[0]
        q = extract(row["public"])[0]
        record = head.split("\n时间: ")[0] + "\n时间: "
        assert record == qs.setdefault(q, record)
    assert labels.keys() <= qs.keys() and len(qs) == 112
    a = [
        {"qid": q, "record": v, "action": labels.get(q)} for q, v in sorted(qs.items())
    ]
    assert all(supported(v["action"], v["record"]) for v in a if v["action"])
    if probe:
        a = a[:24]
    f = [prepare(x["record"]) for x in a]
    arr = np.array([[comparison(v, w) for w in f] for v in f], float)
    i, j = np.triu_indices(len(a), k=1)
    target = np.array(
        [
            float(a[x]["action"] is not None and a[x]["action"] == a[y]["action"])
            for x, y in zip(i, j, strict=True)
        ]
    )
    w, report = fit(arr[i, j], target)
    model = {
        "examples": a,
        "weights": w.tolist(),
        "report": report,
        "source": sha(p / "train.jsonl"),
        "gate": 0.5,
        "actions": sha(Path(__file__).with_name("actions.py")),
        "metric": sha(Path(__file__)),
    }
    (out / "model.json").write_text(
        json.dumps(model, ensure_ascii=False, indent=2), "utf8"
    )
    stored = load(out / "model.json")
    assert stored == model
    print(report, flush=True)
    if probe:
        return
    groups = np.array([norm(z["record"]) for z in a])
    cv = []
    counts = Counter()
    for g in np.unique(groups):
        test = groups == g
        keep = ~(test[i] | test[j])
        wc, _ = fit(arr[i[keep], j[keep]], target[keep])
        library = [z for z, b in zip(a, test, strict=True) if not b]
        for u in np.where(test)[0]:
            action, source, prob = pick(library, expit(arr[u, ~test] @ wc))
            z = a[u]
            accept = bool(
                action and prob >= model["gate"] and supported(action, z["record"])
            )
            counts["n"] += 1
            counts["labeled"] += int(bool(z["action"]))
            counts["covered"] += int(accept)
            counts["correct"] += int(accept and action == z["action"])
            cv.append(
                {
                    "qid": z["qid"],
                    "target": z["action"],
                    "source": source,
                    "pred": action,
                    "p": prob,
                    "accept": accept,
                }
            )
    write(out / "cv.jsonl", cv)
    print(counts)
    (out / "cv.json").write_text(
        json.dumps(dict(counts, groups=len(set(groups))), indent=2), "utf8"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), "--probe" in sys.argv)
