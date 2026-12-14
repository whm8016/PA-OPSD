"""CPU candidate-set distillation on the fixed, session-isolated Bridge split."""

import argparse
import json
import platform
import traceback
from pathlib import Path
from runpy import run_path

import numpy as np
import scipy
import sklearn
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from scripts.experiments.tutoring_screen.run import f1, load, sha

SEEDS = (20261211, 20261212, 20261213)
EPOCHS = 4
LR = 0.2
K = 4
DIM = 2048


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def log(stream, value):
    print(json.dumps(value, ensure_ascii=False), file=stream)


def text_hash(text):
    return sha(text.encode("utf8"))


def weight_hash(weights):
    return sha(np.ascontiguousarray(weights).tobytes())


def collect():
    train, dev, removed, paths = load("bridge")
    if (len(train), len(dev)) != (365, 71):
        raise ValueError("unexpected Bridge split")
    classes = sorted(run_path(str(paths[0]))["STRATEGIES_N2V"])
    assert len(classes) == 11
    raw = {p.stem: json.loads(p.read_bytes()) for p in paths[1:]}
    rows = train + dev
    replies = []
    for uid, _, _, _, _ in rows:
        split, index, cid = uid.split("/", 2)
        source = raw[split][int(index)]
        assert source["c_id"] == cid and source["c_r_"]
        assert all(t["user"] == "tutor" for t in source["c_r_"])
        replies.append(" ".join(t["text"] for t in source["c_r_"]))
    groups = sorted(
        {r[1] for r in train}, key=lambda g: text_hash("bridge-start-v1/" + g)
    )
    common = set(groups[: len(groups) * 2 // 3])
    split = ["anchor" if r[1] in common else "continue" for r in train] + ["dev"] * len(
        dev
    )
    parts = {
        s: np.flatnonzero(np.array(split) == s) for s in ("anchor", "continue", "dev")
    }
    for a, b in (("anchor", "continue"), ("anchor", "dev"), ("continue", "dev")):
        for col in (1, 2):
            left = {" ".join(rows[i][col].lower().split()) for i in parts[a]}
            right = {" ".join(rows[i][col].lower().split()) for i in parts[b]}
            if left & right:
                raise ValueError(f"overlap {col} between {a} and {b}")
    enc = HashingVectorizer(
        n_features=DIM,
        alternate_sign=False,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\w+|[^\w\s]",
    )
    prefix = enc.transform(r[2] for r in rows)
    private = enc.transform(replies)
    bias = csr_matrix(np.ones((len(rows), 1)))
    public = hstack([prefix, csr_matrix(private.shape), bias], format="csr")
    privileged = hstack([prefix, private, bias], format="csr")
    y = np.array([classes.index(r[4]) for r in rows])
    manifest = [
        {
            "id": r[0],
            "session": r[1],
            "split": s,
            "gold": r[4],
            "public_sha256": text_hash(r[2]),
            "teacher_reply_sha256": text_hash(reply),
        }
        for r, s, reply in zip(rows, split, replies)
    ]
    return (
        rows,
        classes,
        parts,
        public,
        privileged,
        y,
        manifest,
        {str(p): sha(p.read_bytes()) for p in paths},
        removed,
    )


def train_step(w, x, y, teacher_scores, candidates):
    features, values = x.indices, x.data
    scores = values @ w[features]
    target = (
        np.eye(len(scores))[y]
        if candidates is None
        else softmax(teacher_scores[candidates])
    )
    cols = np.arange(len(scores)) if candidates is None else candidates
    logs = scores[cols] - logsumexp(scores[cols])
    loss = -target @ logs
    if candidates is not None:
        loss += target @ np.log(target)
    error = np.exp(logs) - target
    grad = values[:, None] * error
    w[np.ix_(features, cols)] -= LR * grad
    return float(loss), float(np.linalg.norm(grad)), target


def measure(rows, y, dev, predictions):
    n = next(iter(predictions.values())).shape[1]
    groups, inverse = np.unique([rows[i][1] for i in dev], return_inverse=True)
    rng = np.random.default_rng(20261211)
    draws = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=2000)
    use = np.bincount(y[dev], minlength=n) > 0
    metrics, boots = {}, {}
    for name, probs in predictions.items():
        pred = probs.argmax(1)
        cells = np.zeros((len(groups), n, n), dtype=int)
        np.add.at(cells, (inverse, y[dev], pred), 1)
        cm = cells.sum(0)
        boots[name] = f1(
            (draws @ cells.reshape(len(groups), -1)).reshape(-1, n, n), use
        )
        metrics[name] = {
            "macro_f1": float(f1(cm, use)),
            "hits": int(cm.trace()),
            "support": cm.sum(1).tolist(),
            "recall": (cm.diagonal() / np.maximum(1, cm.sum(1))).tolist(),
            "matrix": cm.tolist(),
        }
    pairs = {}
    for a, b in (
        ("T", "A"),
        ("B", "A"),
        ("C", "A"),
        ("D", "A"),
        ("D", "B"),
        ("D", "C"),
    ):
        ha = predictions[a].argmax(1) == y[dev]
        hb = predictions[b].argmax(1) == y[dev]
        pairs[a + "-" + b] = {
            "delta": metrics[a]["macro_f1"] - metrics[b]["macro_f1"],
            "ci95": np.percentile(boots[a] - boots[b], [2.5, 97.5]).tolist(),
            "fixed": int((ha & ~hb).sum()),
            "broken": int((~ha & hb).sum()),
        }
    return metrics, pairs


def execute(out):
    rows, labels, part, pub, priv, y, manifest, inputs, removed = collect()
    anchor, cont, dev = (part[k] for k in ("anchor", "continue", "dev"))
    save(out / "manifest.json", manifest)
    save(
        out / "config.json",
        {
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "lr": LR,
            "candidates": K,
            "dimensions": DIM,
            "labels": labels,
            "inputs": inputs,
            "source_sha256": sha(Path(__file__).read_bytes()),
            "removed": removed,
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "sklearn": sklearn.__version__,
                "scipy": scipy.__version__,
            },
        },
    )
    # The explicit last feature is the bias for both views.
    model = LogisticRegression(
        C=4, class_weight="balanced", fit_intercept=False, max_iter=1000, tol=1e-7
    )
    model.fit(vstack([pub[anchor], priv[anchor]]), np.tile(y[anchor], 2))
    assert (
        list(model.classes_) == list(range(len(labels)))
        and model.n_iter_.max() < model.max_iter
    )
    teacher = np.ascontiguousarray(model.coef_.T)
    teacher.setflags(write=False)
    fingerprint = weight_hash(teacher)
    np.save(out / "anchor_teacher.npy", teacher)
    teacher_public, teacher_private = pub @ teacher, priv @ teacher
    summaries = {}
    for seed in SEEDS:
        folder = out / str(seed)
        folder.mkdir()
        order_rng, noise_rng = [
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
        ]
        weights = {k: teacher.copy() for k in "BCD"}
        different = 0
        grad_max = dict.fromkeys(weights, 0.0)
        steps = 0
        with (folder / "updates.jsonl").open("x", encoding="utf8") as updates:
            for _ in range(EPOCHS):
                for i in order_rng.permutation(cont):
                    x = pub[i]
                    noise = noise_rng.gumbel(size=len(labels))
                    state_scores = np.asarray(x @ weights["D"]).ravel()
                    candidates = {
                        k: np.sort(np.argsort(scores + noise)[-K:])
                        for k, scores in (("C", teacher_public[i]), ("D", state_scores))
                    }
                    different += int(
                        not np.array_equal(candidates["C"], candidates["D"])
                    )
                    record = {"step": steps + 1, "id": rows[i][0], "gold": int(y[i])}
                    for name, w in weights.items():
                        chosen = candidates.get(name)
                        loss, grad, target = train_step(
                            w, x, y[i], teacher_private[i], chosen
                        )
                        if not np.isfinite(loss + grad):
                            raise ValueError("nonfinite update")
                        grad_max[name] = max(grad, grad_max[name])
                        record[name] = {
                            "loss": loss,
                            "grad_norm": grad,
                            "candidates": chosen.tolist()
                            if chosen is not None
                            else None,
                            "target": target.tolist(),
                        }
                    log(updates, record)
                    steps += 1
        probs = {
            "A": softmax(teacher_public[dev], axis=1),
            "T": softmax(teacher_private[dev], axis=1),
        }
        deltas = {}
        for name, w in weights.items():
            deltas[name] = float(np.linalg.norm(w - teacher))
            assert grad_max[name] > 0 and deltas[name] > 0
            np.save(folder / (name + ".npy"), w)
            probs[name] = softmax(pub[dev] @ w, axis=1)
        assert weight_hash(teacher) == fingerprint
        with (folder / "predictions.jsonl").open("x", encoding="utf8") as pred:
            for j, i in enumerate(dev):
                log(
                    pred,
                    {
                        "id": rows[i][0],
                        "session": rows[i][1],
                        "gold": labels[y[i]],
                        "probs": {k: v[j].tolist() for k, v in probs.items()},
                        "pred": {k: labels[v[j].argmax()] for k, v in probs.items()},
                    },
                )
        metrics, pairs = measure(rows, y, dev, probs)
        summaries[seed] = {
            "steps": steps,
            "candidates_different": different,
            "teacher_before": fingerprint,
            "teacher_after": weight_hash(teacher),
            "weight_delta": deltas,
            "max_gradient": grad_max,
            "metrics": metrics,
            "paired": pairs,
        }
        save(folder / "scores.json", summaries[seed])
    save(out / "summary.json", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "status.json",
        {"status": "running", "gpu_updates": 0, "semantic_calls": 0},
    )
    try:
        with threadpool_limits(limits=1):
            execute(out)
    except BaseException:
        save(
            out / "status.json",
            {
                "status": "failed",
                "error": traceback.format_exc(),
                "gpu_updates": 0,
                "semantic_calls": 0,
            },
        )
        raise
    save(
        out / "status.json",
        {"status": "complete", "gpu_updates": 0, "semantic_calls": 0},
    )
