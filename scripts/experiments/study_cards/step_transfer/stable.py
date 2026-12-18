"""Resolve exact evidence ties by first mention in the draft, then prompt-independent record order."""

import copy
import json
import sys
from itertools import permutations
from pathlib import Path

from ..grounded_opd.align import fields
from .metric import load, read, sha, write
from .policy import policy


def replace(public, records):
    current, card, end = fields(public[1]["content"])
    out = copy.deepcopy(public)
    card["可引用历史"] = records
    out[1]["content"] = (
        current
        + "学情记录\n"
        + json.dumps(card, ensure_ascii=False)
        + "\n预测诊断："
        + end
    )
    return out


def check(root, out):
    assert __debug__
    out.mkdir()
    model = load(root / "fit02/model.json")
    baseline = read(root / "write04/responses.jsonl")
    rows = []
    for r, b in zip(read(root / "input02/public.jsonl"), baseline, strict=True):
        assert r["id"] == b["id"]
        p, a = r["public"], r["base"]
        _, card, _ = fields(p[1]["content"])
        c = card["可引用历史"]
        ref = policy(p, a, model)
        alternatives = set(permutations(c))
        assert all(
            policy(replace(p, list(order)), a, model) == ref for order in alternatives
        )
        rows.append(
            {
                "id": r["id"],
                "n": len(alternatives),
                "same": ref == (b["content"], b["trace"]),
                "content": ref[0],
                "trace": ref[1],
            }
        )
    assert len(rows) == 140 and all(r["same"] for r in rows)
    write(out / "responses.jsonl", rows)
    summary = {
        "n": len(rows),
        "same": sum(r["same"] for r in rows),
        "permutations": sum(r["n"] for r in rows),
        "code": sha(Path(__file__)),
    }
    print(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), "utf8")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
