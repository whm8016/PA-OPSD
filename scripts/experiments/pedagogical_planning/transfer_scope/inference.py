"""Frozen CPU inference from public user text, catalog embeddings and old Memory answers only."""

from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack

from ..event_readout.features import unpack
from .common import LABELS, emb, go, lines, load, read, root, write
from .isolate import pool
from .prepare import clean, form, pair, stats
from .remember import flags, revise, score, signals


def attach(item, bank):
    t = clean(item)
    if t not in bank:
        raise ValueError("Missing frozen BGE text in this study's cache")
    item.update(v=bank[t], form=form(item), seen=True)


def feed(prompts, bank):
    features = []
    events = []
    for j, text in enumerate(prompts):
        h, c, _qs = unpack(text)
        attach(c, bank)
        p = [v for v in h if v["date"] < c["date"]]
        for i, e in enumerate(p):
            if e["qid"] == c["qid"] or not e["tags"] & c["tags"]:
                continue
            attach(e, bank)
            events.append(
                [
                    j,
                    i,
                    e["ok"],
                    (c["date"] - e["date"]).total_seconds() / 86400,
                    *pair(c, e),
                ]
            )
        shape = [
            c["form"][3],
            c["form"][4],
            len(c["ops"]),
            int("image_" in c["body"]),
            len(c["form"][2]),
            len(c["tags"]),
        ]
        features.append([stats(h, c), stats(p, c), clean(c), c["v"], shape])
    return dict(
        zip(
            ["prefix", "strict", "text", "sem", "shape"],
            map(np.asarray, zip(*features, strict=True)),
            strict=True,
        )
    ), np.array(events).reshape(-1, 22)


def frozen(feat, ev, folder, view):
    d = Path(folder) / "d02"
    model = joblib.load(d / (view + ".joblib"))
    cut = load(d / "selection.json")[view + "_calibrated"]["threshold"]
    learners = joblib.load(d / "relations.joblib")
    s = feat[view]
    text = feat["text"]
    if len(ev):
        probs = np.mean(
            [learners[f, f].predict_proba(ev[:, 4:])[:, 1] for f in range(5)], axis=0
        )
        rel = pool(ev, probs, len(text))
    else:
        rel = np.zeros((len(text), 12))
    rv = model["rs"].transform(rel).clip(-4, 4)
    fv = model["fs"].transform(s).clip(-4, 4)
    shape = model["ts"].transform(feat["shape"]).clip(-4, 4)
    sem = (feat["sem"] - model["mu"]) / model["m"]
    word = model["tf"].transform(text)

    def logits(branch, cols):
        return model[branch].decision_function(hstack([word, *cols], format="csr"))

    a = logits("surface", [fv[:, :10] * 0.40, fv[:, 13:] * 0.15])
    b = logits("semantic", [sem, shape * 0.12, fv * 0.24])
    c = logits("relation", [sem, shape * 0.12, fv * 0.24, rv * 0.13])
    binary = logits(
        "with_table",
        [sem, shape * 0.10, fv[:, [0, 2, 4, 5, 7, 10, 11, 12]] * 0.095, rv * 0.085],
    )
    u = (a + b + c) / 3
    pred = u.argmax(1)
    tree = model["gate"]
    ps = tree.predict_proba(s[:, :6])
    cls = tree.classes_[ps.argmax(1)]
    confident = (ps.max(1) >= 0.90) & (cls <= 1)
    pred[confident] = cls[confident]
    pred[(s[:, 2] > 0.8) & (s[:, 3] > 4)] = 0
    pred[(s[:, 2] < 0.5) | (s[:, 0] == 0)] = 1
    diff = u[:, 3] - u[:, 2] + binary
    return np.where(pred < 2, pred, 2 + (diff > cut).astype(int)), diff


def infer(folder, prompts, prior):
    p = Path(folder)
    bank = dict(
        zip(load(emb / "texts.json"), np.load(emb / "embedding.npy"), strict=True)
    )
    x, ev = feed(prompts, bank)
    d = {view: frozen(x, ev, p, view) for view in ["prefix", "strict"]}
    gate = joblib.load(p / "m01/model.joblib")
    cut = load(p / "m01/selection.json")["threshold"]
    result = []
    for j, (text, old) in enumerate(zip(prompts, prior, strict=True)):
        h, c, qs = unpack(text)
        events = h + [c]
        confidence = score(
            gate, [signals(q) for q in qs], np.array([flags(q, events) for q in qs])
        )
        m = [
            revise(q, events, a, b, cut)
            for q, a, b in zip(qs, old, confidence, strict=True)
        ]
        result.append(
            {
                "diagnosis": {k: LABELS[v[0][j]] for k, v in d.items()},
                "margin": {k: float(v[1][j]) for k, v in d.items()},
                "memory": m,
            }
        )
    return result


def run(out, folder):
    p = Path(folder)
    baseline = list(read(root / "harness_memory_20261216_r4/blind.jsonl"))
    rows = [
        *read(root / "gold_evidence_first/inputs_v1/stage2.jsonl"),
        *read(root / "gold_evidence_first/inputs_v1/dev_prompts.jsonl"),
    ]
    prompts = [v["messages"][1]["content"] for v in rows]
    predictions = infer(p, prompts, [v["after"] for v in baseline])
    maximum = 0.0
    for r, b, o, d, m in zip(
        rows,
        baseline,
        predictions,
        read(p / "d02/predictions.jsonl"),
        read(p / "m01/predictions.jsonl"),
        strict=True,
    ):
        assert r["sample_id"] == b["id"] == d["id"] == m["id"]
        o["id"] = b["id"]
        for view in ["prefix", "strict"]:
            assert o["diagnosis"][view] == LABELS[d["diagnosis"][view + "_calibrated"]]
            maximum = max(
                maximum, abs(o["margin"][view] - d["margin"][view + "_with_table"])
            )
        assert o["memory"] == m["new"]
    assert maximum < 1e-6 and len(predictions) == 280
    lines(out / "predictions.jsonl", predictions)
    write(
        out / "verified.json",
        {"n": len(rows), "diagnoses": 560, "answers": 840, "max_margin_error": maximum},
    )
    print(load(out / "verified.json"))


if __name__ == "__main__":
    go(run)
