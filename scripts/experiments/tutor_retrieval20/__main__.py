"""CPU command line. Rank first, evaluate only against an immutable receipt."""

import argparse
import json
import re
import shutil
import traceback
from datetime import datetime

from ..dk_teacher128 import dump, lines, read, rows, sha
from . import METHODS, PINS, ROOT, SPLITS, SRC
from .ranking import replay

CODE = ("__init__.py", "ranking.py", "__main__.py")


def stage(tag):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,48}", tag):
        raise ValueError("Invalid stage")
    return ROOT / tag


def log(dest, state, **fields):
    with (dest / "status.jsonl").open("a", encoding="utf8") as f:
        print(
            json.dumps(
                {
                    "date": datetime.now().astimezone().isoformat(),
                    "state": state,
                    **fields,
                },
                ensure_ascii=False,
            ),
            file=f,
        )


def plan():
    return {
        "purpose": "Diagnostic of already indexed references. No tuning or selection from references.",
        "code": {k: sha(SRC / k) for k in CODE},
        "input": {str(k): v for k, v in PINS.items()},
        "upstream": "ba40af3b9e976f5960c42a15a645c0e9c3a7d718",
        "fit": 128,
        "dev": 140,
        "all_candidates": 199,
        "trained": 0,
        "models": 0,
        "api": 0,
        "methods": list(METHODS),
        "budget": [1, 2],
        "eligible": "strictly prior; other id; off the unchanged card. Take latest event per id; tie by original position. No outcome features.",
        "sort": "Latest. Knowledge Jaccard then recency. Digit-stripped bigram BM25 then recency. "
        "Alternating BM25 and tags. Static text-only same operation, then requested role, then condition, with alternating fallback. "
        "Empty or exhausted topical lists use recency. Formula codes and corpus built without student observations.",
        "evaluation": "After locking both splits: exact non-current single bracketed ids in Content. "
        "Report already on card, extra off-card strict matches, first match, full person/set coverage, and budget or timestamp ceilings. "
        "Also audit same static near-duplicate cluster as referenced id, distinct id, excluding image-bearing pairs for the text-only subset. "
        "Review repeated prior results after selection. A cluster match is not equivalence proof or a usefulness judgment.",
    }


def inventory(data):
    return {
        "n": len(data),
        "questions": len({r["current"] for r in data}),
        "card_records": sum(sum(map(len, r["visible"].values())) for r in data),
        "card_ids": sum(len(r["visible"]) for r in data),
        "boundary": {
            k: sum(r["boundary"].get(k, 0) for r in data)
            for k in (
                "same",
                "future",
                "current",
                "visible",
                "eligible_events",
                "repeats",
            )
        },
        "distinct_candidates": sum(len(r["candidates"]) for r in data),
        "minimum_candidates": min(len(r["candidates"]) for r in data),
        "current_static_formula": sum(r["math"] for r in data),
        "same_operation": sum(
            any(s["relation"][0] for s in r["candidates"].values()) for r in data
        ),
        "formula_changes": {
            str(n): sum(
                r["ranking"]["alternating"][:n] != r["ranking"]["formula"][:n]
                for r in data
            )
            for n in (1, 2)
        },
        "fewer_than_two_positive": {
            k: sum(r["raw_coverage"][k] < 2 for r in data)
            for k in ("tags", "bm25", "alternating")
        },
    }


def freeze(dest):
    src = dest / "source"
    src.mkdir()
    for k in CODE:
        shutil.copyfile(SRC / k, src / k)
    dump(dest / "plan.json", plan())
    data = replay()
    summary = {s: inventory(data[s]) for s in SPLITS}
    for s in SPLITS:
        lines(dest / (s + ".jsonl"), data[s])
    dump(dest / "summary.json", summary)
    frozen = {
        "stamp": datetime.now().astimezone().isoformat(),
        "files": {
            str(p.relative_to(dest)): sha(p)
            for p in sorted(dest.rglob("*"))
            if p.is_file() and p.name != "status.jsonl"
        },
        "rank_only": True,
    }
    dump(dest / "frozen.json", frozen)
    print(sha(dest / "frozen.json"), summary, flush=True)


def verify(rank):
    meta = read(rank / "frozen.json")
    assert meta["rank_only"] and all(
        sha(rank / name) == h for name, h in meta["files"].items()
    )
    assert plan() == read(rank / "plan.json")
    data = {s: rows(rank / (s + ".jsonl")) for s in SPLITS}
    assert {s: inventory(data[s]) for s in SPLITS} == read(rank / "summary.json")
    assert data == replay()
    return data


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze").add_argument("stage")
    for k in ("score", "check"):
        a = sub.add_parser(k)
        a.add_argument("stage")
        a.add_argument("frozen")
        if k == "check":
            a.add_argument("score")
    a = parser.parse_args()
    dest = stage(a.stage)
    dest.mkdir(exist_ok=False, parents=True)
    log(dest, "start", command=a.command)
    try:
        if a.command == "freeze":
            freeze(dest)
        else:
            rank = stage(a.frozen)
            data = verify(rank)
            log(dest, "replayed_before_opening_refs", source=sha(rank / "frozen.json"))
            from .scoring import run

            run(dest, rank, data, stage(a.score) if a.command == "check" else None)
        log(dest, "complete")
    except BaseException:
        log(dest, "failed", trace=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
