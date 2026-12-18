"""Independent reconstruction of paired log odds and greedy digit paths."""

import json
import sys
from collections import defaultdict
from math import exp, fsum, isclose
from pathlib import Path

from .prepare import load, read, sha


def independently(r, digits):
    a, b = r["a"], r["b"]
    left, right = r["digit_logp"]
    gap = [u - v for u, v in zip(left[-1], right[-1], strict=True)]

    def d(offset):
        return 0.5 * (gap[a + offset] - gap[b + offset])

    effect = d(-1) - d(-2)
    prefix = list(map(int, r["high"]))
    seq = [[digits[x] for x in prefix + [end - 1]] for end in (a, b)]
    hits = sum(u == v for u, v in zip(seq, r["greedy"], strict=True))

    def path(side, end):
        return exp(fsum(side[i][x] for i, x in enumerate(prefix + [end - 1])))

    mass = (path(left, a) + path(right, b)) / 2
    null = (path(left, b) + path(right, a)) / 2
    return {
        "prev": d(-1),
        "prev2": d(-2),
        "contrast": effect,
        "copy": d(0),
        "prev_free": hits / 2,
        "prev_mass": mass,
        "prev_null": null,
        "successor": d(1) - d(2),
        "direction": d(-1) - d(1),
        "mass_change": mass - null,
    }


def run(p, mode, stats, out):
    assert __debug__ and mode in ("probe", "full")
    part = p / mode
    cfg = load(part / "verified.json")
    digits = cfg["binding"]["config"]["digits"]
    table = read(stats / "paired.jsonl")
    ref = load(stats / "summary.json")["all"]
    assert len(table) == cfg["rows"] == ref["n"]
    result = {}
    for k, v in cfg["files"].items():
        src = part / (k + ".jsonl")
        assert sha(src) == v["hash"]
        arms = read(src)
        q = defaultdict(list)
        groups = defaultdict(list)
        totals = defaultdict(list)
        for raw, row in zip(arms, table, strict=True):
            x = independently(raw, digits)
            assert raw["id"] == row["id"] and raw["qid"] == row["qid"]
            for key, value in x.items():
                assert isclose(value, row[k][key], abs_tol=1e-11)
                totals[key].append(value)
            q[row["qid"]].append(x["contrast"])
            groups[str(row["a"]) + "-" + str(row["b"])].append(x["contrast"])
        for key, values in totals.items():
            assert isclose(
                fsum(values) / len(table), ref[k][key]["mean"], abs_tol=1e-11
            )
        assert len(q) == ref["clusters"]
        effect = fsum(totals["contrast"])
        leave = [
            (effect - fsum(g)) / (len(table) - len(g))
            for g in q.values()
            if len(g) < len(table)
        ]
        equal = fsum(fsum(v) / len(v) for v in q.values()) / len(q)
        assert isclose(equal, ref[k]["contrast"]["equal_questions"], abs_tol=1e-11)
        result[k] = {
            "patterns": {
                s: {"n": len(g), "mean": fsum(g) / len(g)} for s, g in groups.items()
            },
            "drop_question_bounds": [min(leave), max(leave)] if leave else None,
            "greedy_prev": int(sum(totals["prev_free"]) * 2),
            "positive_persons": sum(v > 0 for v in totals["contrast"]),
            "n": len(table),
            "checks": len(totals) * len(table),
        }
        print(k, result[k])
    out.mkdir()
    report = {
        "results": result,
        "stats": sha(stats / "summary.json"),
        "raw": sha(part / "verified.json"),
        "code": sha(Path(__file__)),
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2), "utf8")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
