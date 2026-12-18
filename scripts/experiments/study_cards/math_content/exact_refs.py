"""Post hoc check holding the full ordered sequence of bracketed historical IDs fixed."""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .audit import bound, contrast_weights
from .compare import aggregate, load, read, sha, val, write


def identify(r):
    return tuple(q for q in re.findall(r"\[(\d+)\]", r["text"]) if q != r["qid"])


def match(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["backed"] and r["flag"] != "unclear":
            refs = identify(r)
            assert refs and set(refs) <= set(r["good"])
            groups[(r["i"], r["qid"])][refs].append(r)
    people = []
    for (i, q), records in groups.items():
        hits = []
        for key, part in records.items():
            w = contrast_weights(part)
            if w is None:
                continue
            pos = [r for r in part if r["flag"] == "no_explicit_error"]
            neg = [r for r in part if r["flag"] == "error"]
            diff = (
                np.mean([val(r) for r in pos], 0)
                - np.mean([val(r) for r in neg], 0)[::-1]
            )
            np.testing.assert_allclose(diff[:, 4], bound(part, w), atol=1e-10)
            hits.append(
                {
                    "refs": key,
                    "positive": [r["arm"] for r in pos],
                    "negative": [r["arm"] for r in neg],
                    "delta": diff.tolist(),
                }
            )
        if hits:
            people.append(
                {
                    "i": i,
                    "qid": q,
                    "groups": hits,
                    "delta": np.mean([r["delta"] for r in hits], 0).tolist(),
                }
            )
    return people


def run(root, out):
    assert __debug__
    p = root / "panel01/responses.jsonl"
    assert sha(p) == load(root / "stats01/summary.json")["input"]
    rows = read(p)
    out.mkdir()
    summary = {"input": sha(p), "source": sha(Path(__file__))}
    for k, subset in {
        "all": rows,
        "below_cap": [r for r in rows if not r["cap"]],
        "without3816": [r for r in rows if r["qid"] != "3816"],
        "masked": [r for r in rows if r["arm"] != "uniform"],
        "new": [r for r in rows if r["additional"]],
    }.items():
        people = match(subset)
        write(out / (k + ".jsonl"), people)
        s = summary[k] = aggregate(
            [r["delta"] for r in people], [r["qid"] for r in people]
        )
        if s:
            print(
                k,
                s["n"],
                s["clusters"],
                s["positive"],
                *[np.round(np.array(s[key])[:, 4], 3) for key in ["bounds", "ci"]],
            )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), "utf8"
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
