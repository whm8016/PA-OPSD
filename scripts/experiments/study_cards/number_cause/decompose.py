"""Post-hoc identity for two fixed models. No causal mediation assumptions."""

import json
import sys
from pathlib import Path

import numpy as np

from .analysis import summarize
from .prepare import load, read, sha, write


def factors(r, offset):
    lp = np.array(r["digit_logp"])
    pre = np.array([int(x) for x in r["high"]])
    num = np.array([r["a"], r["b"]])
    f = np.exp(lp[:, np.arange(len(pre)), pre].sum(1))
    g = np.exp(lp[np.arange(2), -1, num + offset])
    return f, g


def parts(f, g, h, j):
    prefix = (h - f) * (g + j) * 0.5
    last = (j - g) * (f + h) * 0.5
    delta = h * j - f * g
    np.testing.assert_allclose(prefix + last, delta, atol=1e-14, rtol=0)
    return {
        "prefix": float(prefix.mean()),
        "last": float(last.mean()),
        "total": float(delta.mean()),
    }


def run(root, out):
    assert __debug__
    v = load(root / "full/verified.json")
    old = read(root / "stats01/paired.jsonl")
    names = list(v["files"])
    assert names == ["sft420", "uniform", "paired"]
    raw = {}
    for a in names:
        f = root / "full" / (a + ".jsonl")
        assert sha(f) == v["files"][a]["hash"]
        raw[a] = read(f)
        assert [r["id"] for r in raw[a]] == [r["id"] for r in old]
    out.mkdir()
    rpt = {}
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        before, after = names[i], names[j]
        name = after + "-" + before
        rows = []
        for l, r in enumerate(old):
            x, y = raw[before][l], raw[after][l]
            z = {"id": r["id"], "qid": r["qid"]}
            for k, t in [("prev", -1), ("next", 1), ("copy", 0)]:
                z[k] = parts(*factors(x, t), *factors(y, t))
                np.testing.assert_allclose(
                    z[k]["total"],
                    r[after][k + "_mass"] - r[before][k + "_mass"],
                    atol=1e-12,
                )
            rows.append(z)
        write(out / (name + ".jsonl"), rows)
        result = rpt[name] = summarize(rows, ["prev", "next", "copy"])
        print(
            name,
            {
                k: [
                    round(result["prev"][k]["mean"], 6),
                    [round(u, 6) for u in result["prev"][k]["ci"]],
                ]
                for k in ["prefix", "last", "total"]
            },
        )
    (out / "results.json").write_text(
        json.dumps(
            {
                "code": sha(Path(__file__)),
                "data": sha(root / "full/verified.json"),
                "results": rpt,
            },
            indent=2,
        ),
        "utf8",
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
