"""Public-only completion test and lazy policy replay. Read neither gold text nor scores."""

import json
import re
import sys
from itertools import permutations
from pathlib import Path

from ..lesson_rank.pack import FOLDERS, NAMES, ROOT, extract, load, read, sha, write

PACK = ROOT / "lesson_rank_20261216_r1/pack01"
FIRST = "uniform"
SECOND = "repair"
LIMIT = 192


def finished(text):
    return bool(re.search(r'[。！？!?…\.][）】」』”’"\'\)\]*\s]*\Z', text))


def choose(items, first, others, cap_only=False):
    bill = [first]
    a = items[first]
    if a["n"] == LIMIT and (cap_only or not a["ends"]):
        for k in others:
            bill.append(k)
            if items[k]["ends"]:
                return k, bill
    return first, bill


def key(a, b):
    return a + "__" + b


def run(out):
    assert __debug__
    out.mkdir()
    meta = load(PACK / "manifest.json")
    assert sha(PACK / "public.jsonl") == meta["dev"] and NAMES == meta["names"]
    rows = read(PACK / "public.jsonl")
    assert len(rows) == len({r["id"] for r in rows}) == 140
    cases = [
        {
            "id": r["id"],
            "qid": extract(r["public"])[0],
            "items": {},
            "source": {},
            "bill": {},
        }
        for r in rows
    ]
    for i, d in enumerate(FOLDERS):
        path = d / "generate/responses.jsonl"
        assert sha(path) == meta["sources"][d.name]["dev"]
        for z, r, case in zip(read(path), rows, cases, strict=True):
            tokens = z["tokens"]
            assert 0 < len(tokens) <= LIMIT and (
                len(tokens) == LIMIT or tokens[-1] == 151645
            )
            assert z["id"] == r["id"] and z["content"] == r["texts"][i]
            item = case["items"][d.name] = {
                "n": len(tokens),
                "eos": tokens[-1] == 151645,
                "ends": finished(z["content"]),
                "prompt": len(z["prompt"]),
            }
            digest = sha_list(z["prompt"])
            assert case.setdefault("prompt_hash", digest) == digest
            assert item["n"] > 0
    for row in cases:

        def add(name, first, others, cap_only=False, row=row):
            sel, bill = choose(row["items"], first, others, cap_only)
            row["source"][name] = sel
            row["bill"][name] = bill

        for a in NAMES:
            add(a, a, [])
        for a, b in permutations(NAMES, 2):
            add(key(a, b), a, [b])
        add("main", FIRST, [SECOND])
        add("cap", FIRST, [SECOND], True)
        add("six", FIRST, [SECOND, "paired", "joint314", "sft420", "sft314"])
        assert row["source"]["main"] == row["source"][key(FIRST, SECOND)]
    write(out / "choices.jsonl", cases)
    summary = {
        k: {
            "requested": sum(len(r["bill"][k]) > 1 for r in cases),
            "changes": sum(r["source"][k] != FIRST for r in cases),
        }
        for k in ["main", "cap", "six"]
    }
    lock = {
        "input": meta["dev"],
        "config": sha(PACK / "manifest.json"),
        "plan": sha(out.parent / "预案.md"),
        "names": NAMES,
        "counts": summary,
        "choices": sha(out / "choices.jsonl"),
        "code": sha(Path(__file__)),
        "new_calls": 0,
    }
    (out / "lock.json").write_text(json.dumps(lock, indent=2), "utf8")
    print(summary)


def sha_list(ids):
    import hashlib

    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
