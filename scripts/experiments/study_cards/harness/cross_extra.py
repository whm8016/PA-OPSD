"""Separate exploratory results after the A/B analysis. Never forwards E or R to grading."""

import json
import sys
from collections import Counter
from pathlib import Path

from .cross_analysis import card, compare, dump, fields, measure
from .cross_queue import load, read, sha
from .shared_first import change, shared_first


def run(root, dest):
    assert __debug__
    source = root / "all01/paired.jsonl"
    records = read(source)
    extra = read(root / "extra.jsonl")
    panel = read(root / "panel.jsonl")
    ok = load(root / "extra/verified.json")
    assert ok["sha"] == sha(root / "extra/responses.jsonl") and ok["extra"]["sha"][
        "extra.jsonl"
    ] == sha(root / "extra.jsonl")
    assert ok["binding"] == load(root / "probe/verified.json")["binding"]
    replies = read(root / "extra/responses.jsonl")
    assert [x["id"] for x in replies] == [x["id"] for x in extra if x["source"] == "E"]
    by = {x["i"]: x for x in replies}
    assert len(by) == len(replies) == ok["n"]
    assert len(records) == len(extra) == 140
    for i, (x, job) in enumerate(zip(records, extra, strict=True)):
        a, b = panel[5 * i : 5 * i + 2]
        assert x["id"] == job["id"] == a["id"] and x["i"] == job["i"] + 1 == i + 1
        assert job["public"] == change(a, b)
        src = job["source"]
        entries = card(job)["可引用历史"]
        assert Counter(entries) == Counter(x["B"]["records"])
        assert entries == shared_first(x["A"]["records"], x["B"]["records"])
        if src != "E":
            assert job["public"] == panel[5 * i + "ABCDR".index(src)]["public"]
            x["E"] = dict(x[src], source=src)
            continue
        r = by[i]
        assert r["id"] == x["id"] and r["prediction"] == x["old"] and r["arm"] == "E"
        info = list(map(fields, entries))
        m = measure(
            [v["qid"] for v in info],
            [v["result"] for v in info],
            x["qid"],
            set(x["refs"]),
            r["content"],
            r["tokens"],
        )
        assert m["retrieved"] == x["B"]["retrieved"] and m["good"] == x["B"]["good"]
        x["E"] = dict(
            **m,
            source=src,
            prediction=r["prediction"],
            text=r["content"],
            records=entries,
            prompt_length=len(r["prompt"]),
        )
    result = {}
    for a in "BAR":
        out = result[a + "E"] = {}
        for k, subset in {
            "all": records,
            "cited": [v for v in records if v["refs"]],
            "strict": [v for v in records if v["strict"]],
            "strict_cited": [v for v in records if v["strict"] and v["refs"]],
            "exclude3816": [v for v in records if v["refs"] and v["qid"] != "3816"],
        }.items():
            out[k] = {
                field: compare(subset, a, "E", field)
                for field in (
                    "retrieved",
                    "matched",
                    "exact_matched",
                    "right_match",
                    "only_good",
                    "wrong",
                    "outside",
                    "cap",
                    "empty",
                )
            }
        print(a, "E", out["cited"]["matched"], out["all"]["wrong"])
    result["sources"] = Counter(v["E"]["source"] for v in records)
    result["recovered"] = sum(
        v["A"]["matched"] and not v["B"]["matched"] and v["E"]["matched"]
        for v in records
    )
    result["retained"] = sum(
        not v["A"]["matched"] and v["B"]["matched"] and v["E"]["matched"]
        for v in records
    )
    dest.mkdir()
    dump(dest / "paired.jsonl", records)
    (dest / "summary.json").write_text(json.dumps(result, indent=2), "utf8")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
