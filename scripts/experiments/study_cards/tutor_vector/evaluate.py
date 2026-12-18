"""Re-bind old raw predictions, judge configuration, missing cases and official grades."""

import json
import sys
from pathlib import Path

import numpy as np

from ..completion_policy.evaluate import interval
from ..harness.cross_scores import KEYS, stat
from ..lesson_rank.evaluate import bind
from ..lesson_rank.features import panel
from ..lesson_rank.pack import NAMES, extract, load, read, sha, write
from . import freeze
from .encode import PACK


def run(d, out):
    assert __debug__
    lock = load(d / "lock.json")
    assert (
        lock["n"] == 140
        and lock["plan"] == sha(d.parent / "预案.md")
        and lock["code"] == sha(Path(freeze.__file__))
    )
    assert (
        sha(PACK / "public.jsonl") == lock["candidates"]
        and sha(d / "choices.jsonl") == lock["choices"]
    )
    out.mkdir()
    pub = read(PACK / "public.jsonl")
    choices = read(d / "choices.jsonl")
    cache, info = bind(pub, load(PACK / "manifest.json"))
    rows = []
    for r, c in zip(pub, choices, strict=True):
        assert r["id"] == c["id"] and c["qid"] == extract(r["public"])[0]
        assert c["content"] == r["texts"][c["selection"]["main"]]
        z = {k: k for k in NAMES}
        for key, j in c["selection"].items():
            assert np.argmax(c["scores"][key]) == j
            z[key] = NAMES[j]
        features = {
            k: {t: v["x"][t] for t in ("hist_only", "hist_off", "hist_wrong", "size")}
            for k, v in zip(NAMES, panel(r["public"], r["texts"]), strict=True)
        }
        rows.append(
            {
                "id": c["id"],
                "qid": c["qid"],
                "source": z,
                "scores": {k: v.get(c["id"]) for k, v in cache.items()},
                "features": features,
            }
        )
    write(out / "paired.jsonl", rows)
    results = {}
    for k in rows[0]["source"]:
        part = [r for r in rows if r["scores"][r["source"][k]]]
        both = [r for r in part if r["scores"]["uniform"]]
        vs = {k: 1, "uniform": -1} if k != "uniform" else None
        select = {n: -1 / 6 for n in NAMES}
        select[k] = select.get(k, 0) + 1
        x = [r["features"][r["source"][k]] for r in rows]
        results[k] = {
            "valid": len(part),
            "grade": stat(rows, {k: 1}),
            "delta": stat(rows, vs) if vs else None,
            "vs_pool": interval(rows, select),
            "paired": stat(both, vs) if vs else None,
            "backing": sum(u["hist_only"] for u in x),
            "off": sum(u["hist_off"] for u in x),
            "mean_chars": float(np.mean([u["size"] for u in x])),
        }
        print(
            k,
            len(part),
            [round(u[4], 4) for u in results[k]["grade"]["bounds"]],
            results[k]["backing"],
        )
    contrasts = {
        k: stat(rows, {"main": 1, k: -1})
        for k in choices[0]["selection"]
        if k != "main"
    }
    data = {
        "results": results,
        "contrasts": contrasts,
        "keys": KEYS,
        "receipts": info,
        "lock": lock,
        "code": sha(Path(__file__)),
    }
    (out / "results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False), "utf8"
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
