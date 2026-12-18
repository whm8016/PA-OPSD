"""Rebuild the main result directly from the saved raw scores, without the summarizer."""

from pathlib import Path
from collections import Counter
import sys, json, statistics
from .pack import dump, rows, load, G, digest


def run(out, src, extra):
    out.mkdir()
    root = out.parent
    upper = load(extra / "decomposition.json")
    summary = load(src / "results.json")
    subjects = rows(G / "generate/responses.jsonl")
    old = {
        r["id"]: r["content_scores"]
        for r in rows(G / "evaluation/scores.jsonl")
        if r["arm"] == "uniform"
    }
    new = {
        r["hash"]: r["score"]
        for f in (root / "content").glob("*/scores.jsonl")
        for r in rows(f)
    }
    texts = {r["hash"]: r for r in rows(root / "prep01/texts.jsonl")}
    plan = rows(root / "prep01/plan.jsonl")
    checks = rows(root / "sources01/cites.jsonl")
    sets = {}
    math = {
        x["i"]: x for x in rows(root / "verify02/cases.jsonl") if x["arm"] == "joint42"
    }
    for method in plan[0]["actions"]:
        z = []
        report = Counter()
        for i, (p, original) in enumerate(zip(plan, subjects, strict=True), 1):
            h = p["actions"][method]
            item = texts[h]
            assert item["id"] == original["id"] and p["i"] == i
            assert original["content"].startswith(item["content"])
            a = new.get(
                h,
                old.get(item["id"]) if original["content"] == item["content"] else None,
            )
            b = old.get(item["id"], new.get(p["actions"]["full"]))
            if not a or not b:
                report["unpaired"] += 1
                continue

            def four(t):
                vals = [
                    t[key + "_score"]
                    for key in ("history", "strategy", "coherence", "comprehension")
                ]
                return sum(vals) / 4

            score = four(a)
            z.append(score)
            before = four(b)
            seen = next(x for x in checks if x["i"] == i and x["method"] == method)
            if seen["same"] and original["content"] != item["content"]:
                report["same_cites_rewrite"] += 1
                report["different_history_grade"] += int(
                    a["history_score"] != b["history_score"]
                )
            if i not in math:
                assert original["content"] == item["content"]
                continue
            r = math[i]
            n = len(item["content"])
            assert n in r["ends"] and item["content"] == r["t"][:n]

            def good(chars):
                return bool(
                    r["p"]
                    and r["ends"][r["p"] - 1] <= chars
                    and not any(
                        x and r["ends"][x - 1] <= chars for x in (r["e"], r["d"])
                    )
                )

            after = good(n)
            prior = good(len(r["t"]))
            report["ok"] += int(after)
            if after and not prior:
                report["joint"] += int(score >= before)
                report["rescued"] += 1
            if prior and not after:
                report["damaged"] += 1
            if r["e"] and n < r["ends"][r["e"] - 1]:
                report["error_removed"] += 1
                report["error_removed_better"] += int(score > before)
                report["error_removed_lower"] += int(score < before)
        if not report["unpaired"]:
            assert statistics.mean(z) == summary["all"]["groups"][method]["avg"]
            assert report["joint"] == upper["methods"][method]["joint"][0]
            assert report["rescued"] == upper["methods"][method]["gain"]
            assert report["damaged"] == upper["methods"][method]["lost"]
        sets[method] = dict(report)
    dump(out / "check.json", sets)
    print(sets["live3"])
    files = [
        src / "results.json",
        src / "paired.jsonl",
        src / "audited.jsonl",
        src / "usage.json",
        extra / "decomposition.json",
        out / "check.json",
        Path(__file__),
        *sorted((root / "content").glob("*/*.jsonl")),
    ]
    dump(out / "receipt.json", {str(f): digest(f) for f in files})


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
