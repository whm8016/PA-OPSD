"""Replay with shared concept filtering reconstructed from the public 199 events only."""

import shutil
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np

from .counts import take
from .features import ids, unpack
from .learn import digits, norm
from .refine import decode, multiple, single
from .run import lines, read, sha, source, write


def run(out, p):
    files = [p / "fit01/scores.npz", p / "refine01/decode.joblib"]
    write(
        out / "config.json",
        {
            "inputs": {str(q): sha(q) for q in files},
            "api": 0,
            "posthoc": True,
            "eligibility": "public concept intersection or current, keep other inputs fixed",
        },
    )
    scores = np.load(files[0])["joint"]
    models = joblib.load(files[1])
    meta = list(read(p / "fit01/samples.jsonl"))
    predictions = []
    event_info = {}
    for i, t in enumerate(
        [*source("sft_memory_first"), *source("stage2"), *source("dev_prompts")]
    ):
        key = t["sample_id"]
        assert key == meta[i]["id"]
        h, c, qs = unpack(t["messages"][1]["content"])
        q = qs[1]
        e = h + [c]
        mask = np.array([bool(c["tags"] & v["tags"]) for v in h] + [True])
        event_info[key] = mask
        if i < 420:
            continue
        info = {
            "id": key,
            "split": meta[i]["split"],
            "q": q,
            "related_n": int(mask.sum() - 1),
        }
        for k, allowed in [("full", np.ones_like(mask)), ("related", mask)]:
            ix = np.flatnonzero(allowed)
            ev = [e[a] for a in ix]
            pr = scores[i, 1, ix]
            top = int(pr.argmax())
            many, _full, selected, scoped = multiple(ev, q, pr)
            row = {
                "qs": [q],
                "options": [[single(ev[top], q), many]],
                "selected": [selected],
                "top": [top + 1],
                "scoped": [scoped],
                "absent": [bool(ids(q) and ev[top]["qid"] not in ids(q))],
            }
            pred = decode(row, models)[0]
            pred["positions"] = [int(ix[j - 1] + 1) for j in pred["positions"]]
            info[k] = pred
            info[k + "_raw"] = int((pr >= 0.5).sum())
        predictions.append(info)
    lines(out / "predictions.jsonl", predictions)
    dates = []
    for r in read(p / "date01/facts.jsonl"):
        v = [b["pos"] for b in r["facts"] if event_info[r["id"]][b["pos"] - 1]]
        dates.append(
            {
                "id": r["id"],
                "split": r["split"],
                "qid": r["qid"],
                "question": r["q"],
                "ref": r["ref"],
                "full": r["counts"]["prefix"],
                "related": len(v),
                "related_positions": v,
            }
        )
        print(r["qid"], r["counts"]["prefix"], len(v), r["ref"][:27])
    lines(out / "daily.jsonl", dates)
    for a, r, b in zip(
        predictions,
        read(p / "audit01/paired.jsonl"),
        read(p / "counts01/paired.jsonl"),
        strict=True,
    ):
        assert a["id"] == r["id"] == b["id"]
        assert a["full"] == r["memory"]["structured"][1]
        g = r["ref"][1]
        a.update(reference=g, supported=b["supported"])
        for k in ["full", "related"]:
            ans = a[k]["answer"]
            a[k + "_exact"] = norm(ans) == norm(g)
            a[k + "_num"] = bool(digits(g)) and digits(ans) == digits(g)
            a[k + "_count"] = bool(b["supported"]) and b["target"] == take(ans)
            a[k + "_raw_count"] = bool(b["supported"]) and b["target"] == a[k + "_raw"]
    lines(out / "paired.jsonl", predictions)
    summary = {}
    for split in ["stage2", "dev"]:
        sub = [r for r in predictions if r["split"] == split]
        result = {
            "n": len(sub),
            "changed": sum(r["full"]["answer"] != r["related"]["answer"] for r in sub),
            "supported": sum(r["supported"] for r in sub),
        }
        for test in ["exact", "num", "count", "raw_count"]:
            l, r = ([v[k + "_" + test] for v in sub] for k in ["full", "related"])
            result[test] = [
                sum(l),
                sum(r),
                sum(y and not x for x, y in zip(l, r, strict=True)),
                sum(x and not y for x, y in zip(l, r, strict=True)),
            ]
        summary[split] = result
    write(out / "metrics.json", summary)
    print(summary)


if __name__ == "__main__":
    out, p = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out)
    try:
        run(out, p)
        (out / "status").write_text("complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
