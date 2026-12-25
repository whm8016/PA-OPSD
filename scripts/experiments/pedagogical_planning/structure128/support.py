"""Join the review table only to training students. Inspect deployment availability separately."""

import sys, shutil
from collections import Counter
from .build import ROOT, load, rows, save, sha, TABLE, LAST, LABELS
from ..qwen_md.prepare import STATE


def report(out):
    panel = load(ROOT / "data02/panel.json")
    s = {
        v["sample_id"]: v["channels"]["strict_transfer"]
        for v in rows(STATE / "states.jsonl")
    }
    meta = {v["id"]: v for v in rows(LAST / "local_only.jsonl")}
    reviews = {v["sample_id"]: v for v in rows(TABLE / "train420.jsonl")}
    pairs = {(x["current"], x["old"]): x for x in rows(TABLE / "pairs.jsonl")}
    items = {x["q"]: x for x in rows(TABLE / "items.jsonl")}
    assert (
        len(reviews) == 420
        and set(panel["fit"]) <= set(reviews)
        and not set(panel["dev"]) & set(reviews)
    )
    assert not {meta[k]["q"] for k in panel["dev"]} & {x[0] for x in pairs}
    trained = {
        v["i"] for v in load(ROOT / "data02/math.json") if v["task"] == "choose0"
    }
    stats = {}
    for name, ids in [("train128", panel["fit"]), ("pool420", reviews)]:
        for y in LABELS:
            c = Counter()
            for k in ids:
                m = meta[k]
                v = reviews[k]
                q = v["current"]
                assert m["q"] == q
                if m["diagnosis"] != y:
                    continue
                c["students"] += 1
                c["strict"] += bool(s[k]["n_events"])
                c["current_unknown"] += (
                    s[k].get("missing_reason") == "target_math_unknown"
                )
                c["current_image"] += bool(items[q]["images"])
                c["review_success"] += bool(v["eligible"])
                c["in_candidates"] += bool(
                    {x["q"] for x in m["slots"]} & set(v["eligible"])
                )
                c["variation_success"] += any(
                    pairs[q, o]["kind"] == "变式" for o in v["eligible"]
                )
                c["isomorphic_success"] += any(
                    pairs[q, o]["kind"] == "同构" for o in v["eligible"]
                )
                c["only_wrong_or_mixed"] += not v["eligible"] and bool(
                    v["other_outcomes"]
                )
                c["actual_selection_training"] += m["i"] in trained
            stats[name + " " + y] = c
            print(name, y, list(c.values()))
    stats["table"] = sha(TABLE / "train420.jsonl")
    save(out / "coverage.json", stats)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    report(out)
