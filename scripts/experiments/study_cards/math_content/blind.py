"""Blind the three missing arms, using only the established math panel."""

import json
import random
import sys
from pathlib import Path

from ..lesson_rank.pack import NAMES, REP, ROOT, load, read, sha, write

OLD = ROOT / "step_transfer_20261216_r1/review02/math.jsonl"
PACK = ROOT / "lesson_rank_20261216_r1/pack01"
OTHER = ROOT / "order_consistency_20261216_r1"
NEW = ("sft420", "repair", "paired")


def run(out):
    assert __debug__
    out.mkdir()
    pub = read(PACK / "public.jsonl")
    assert sha(PACK / "public.jsonl") == load(PACK / "manifest.json")["dev"]
    people = read(OLD)
    keys = read(REP / "math_key.jsonl")
    index = sorted({k["idx"] for k in keys})
    assert [r["i"] - 1 for r in people] == index and len(index) == 36
    arr = []
    for i, v in zip(index, people, strict=True):
        assert pub[i]["id"] == v["id"]
        for k in NEW:
            arr.append((i, k, v["qid"], pub[i]["texts"][NAMES.index(k)]))
    random.Random(42).shuffle(arr)
    write(
        out / "lookup.jsonl",
        [{"idx": i, "arm": k, "code": j} for j, (i, k, q, t) in enumerate(arr)],
    )
    write(
        out / "read.jsonl",
        [{"qid": q, "text": t, "code": j} for j, (i, k, q, t) in enumerate(arr)],
    )
    info = {
        "people": index,
        "seed": 42,
        "files": {
            str(p): sha(p)
            for p in [
                Path(__file__),
                PACK / "public.jsonl",
                OLD,
                REP / "math_key.jsonl",
                out / "lookup.jsonl",
                out / "read.jsonl",
                out.parent / "预案.md",
            ]
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), "utf8"
    )
    print(len(arr), len({q for i, k, q, t in arr}))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
