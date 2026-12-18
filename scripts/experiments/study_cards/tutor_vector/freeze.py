"""Select unedited candidates on a public split with no reference vectors in the prediction call."""

import json
import sys
from pathlib import Path

import numpy as np

from . import predict
from .fit import PACK, load, load_data, read, sha, write
from .predict import kernel, pick, tensors, values


def rank(rows, lookup, model, weights):
    assert all("target" not in r for r in rows)
    x = tensors(rows, lookup)
    a = np.arange(420)
    b = np.arange(420, len(rows))
    drafts = x[0][420:]
    mean = x[1][b]
    predictions = {"consensus": mean, "current": x[2][b]}
    for key in ["main", "question", "shuffle"]:
        K = kernel(x, a, b, key == "question")
        predictions[key] = mean + model["alpha"] * (K @ weights[key])
    return {k: np.stack(values(drafts, v)) for k, v in predictions.items()}


def run(d, f, out):
    assert __debug__
    rows, lookup = load_data(d)
    meta = load(f / "model.json")
    assert (
        meta["data"] == sha(d / "done.json")
        and meta["weights"] == sha(f / "weights.npz")
        and meta["code"] == sha(Path(predict.__file__))
    )
    w = np.load(f / "weights.npz")
    rows = [{k: v for k, v in r.items() if k != "target"} for r in rows]
    allowed = {
        s for r in rows for s in [r["question"], *r["good"], *r["bad"], *r["texts"]]
    }
    public = {t: lookup[t] for t in allowed}
    values = rank(rows, public, meta, w)
    out.mkdir()
    v = read(PACK / "public.jsonl")
    items = []
    for i, (r, z) in enumerate(zip(rows[420:], v, strict=True)):
        assert r["id"] == z["id"] and len(r["texts"]) == 6
        sel = {k: int(x[i].argmax()) for k, x in values.items()}
        items.append(
            {
                "id": r["id"],
                "qid": r["qid"],
                "selection": sel,
                "content": z["texts"][sel["main"]],
                "scores": {k: x[i].tolist() for k, x in values.items()},
            }
        )
    for i in [0, 13, 139]:
        single = rank(rows[:420] + [rows[420 + i]], public, meta, w)
        for k, s in single.items():
            np.testing.assert_allclose(s[0], values[k][i], atol=1e-11, rtol=0)
    write(out / "choices.jsonl", items)
    lock = {
        "choices": sha(out / "choices.jsonl"),
        "n": len(items),
        "candidates": sha(PACK / "public.jsonl"),
        "model": sha(f / "model.json"),
        "code": sha(Path(__file__)),
        "plan": sha(out.parent / "预案.md"),
        "new_requests": 0,
    }
    (out / "lock.json").write_text(json.dumps(lock, indent=2), "utf8")
    print({k: np.bincount(pick(x), minlength=6).tolist() for k, x in values.items()})


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]))
