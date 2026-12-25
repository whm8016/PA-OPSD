"""CPU only. Match treatment sizes before looking at trajectory or outcomes."""

import json
from collections import Counter
from datetime import datetime
from itertools import combinations, product
from statistics import mean, median

from ..tutor_harness20.design import build as original_panel
from ..tutor_harness20.design import encode
from . import ARMS, PINS, PROBE, REVIEWED, d


def shorten(public, teacher, card, records, removed):
    # Change only the card in the public segment. The prefix and all teacher notes stay.
    before = json.dumps(card, ensure_ascii=False)
    prior, whole = public[1]["content"], teacher[1]["content"]
    assert whole.startswith(prior) and prior.count(before) == 1
    assert (
        list(records.values()) == card["可引用历史"] and set(removed) <= records.keys()
    )
    compact = [
        "\n".join([s.splitlines()[0], *s.splitlines()[-2:]]) if q in removed else s
        for q, s in records.items()
    ]
    update = {**card, "可引用历史": compact}
    after = json.dumps(update, ensure_ascii=False)
    prefix, suffix = prior.split(before)
    text = prefix + after + suffix + whole[len(prior) :]
    assert text.replace(after, before, 1) == whole
    return [teacher[0], dict(teacher[1], content=text)]


def choose(right, wrong, metadata, view):
    """Maximize matched count. Minimize actual prompt token gap, then time and position gaps."""
    n = min(len(right), len(wrong))
    best = None
    for ww, rr in product(combinations(wrong, n), combinations(right, n)):

        def stamps(subset):
            return sorted(datetime.fromisoformat(metadata[q]["time"]) for q in subset)

        def positions(subset):
            return sorted(metadata[q]["position"] for q in subset)

        seconds = sum(
            abs((t - u).total_seconds())
            for t, u in zip(stamps(ww), stamps(rr), strict=True)
        )
        position = sum(
            abs(i - j) for i, j in zip(positions(ww), positions(rr), strict=True)
        )
        rank = (
            abs(view(ww)[1] - view(rr)[1]),
            seconds,
            position,
            positions(ww),
            positions(rr),
        )
        if best is None or rank < best[0]:
            best = (rank, ww, rr)
    rank, ww, rr = best
    return (
        ww,
        rr,
        {
            "count": n,
            "length_gap": rank[0],
            "time_gap_seconds": rank[1],
            "position_gap": rank[2],
        },
    )


def treatment(original, card, pairs):
    records = {h.splitlines()[0][1:-1]: h for h in card["可引用历史"]}
    good = tuple(q for q, s in records.items() if s.endswith("结果: 正确"))
    wrong = tuple(q for q, s in records.items() if s.endswith("结果: 错误"))
    assert len(good) + len(wrong) == len(records) == len(card["可引用历史"])
    assert set(good) == set(original["allowed"])
    metadata = {}
    for pos, (q, s) in enumerate(records.items()):
        t = s.splitlines()[-2].removeprefix("时间: ")
        assert t < original["strict"]["cutoff"] and q != original["current"]
        hist = original["strict"]["visible"][q]["prior"]
        assert any(x["time"] == t and s.endswith("结果: " + x["result"]) for x in hist)
        kind = pairs.get((q, original["current"]), {}).get("kind", "未核")
        metadata[q] = {
            "position": pos + 1,
            "time": t,
            "correct": q in good,
            "relation": kind,
            "adjacent": abs(int(q) - int(original["current"])) == 1,
            "mixed_history": len({x["result"] for x in hist}) > 1,
        }
    source = original["messages"]
    cache = {}

    def view(take):
        if take not in cache:
            msg = shorten(source["public"], source["joint"], card, records, take)
            cache[take] = msg, len(encode(msg))
        return cache[take]

    ww, rr, match = choose(good, wrong, metadata, view)
    removed = {"W": wrong, "Wm": ww, "Rm": rr}
    messages = {k: source[k] for k in ARMS[:3]}
    lengths = {k: original["lengths"][k] for k in messages}
    for k, v in removed.items():
        messages[k], lengths[k] = view(v)
        assert (messages[k] == source["joint"]) == (not v)
        assert (lengths[k] < lengths["joint"]) == bool(v)
    assert view(tuple(records))[0] == source["brief"]
    assert (messages["W"] == messages["select"]) == (len(good) <= 1)
    assert match["length_gap"] == abs(lengths["Wm"] - lengths["Rm"])
    assert len(ww) == len(rr) and not set(ww) & set(rr)
    assert set(ww) <= set(wrong) and set(rr) <= set(good)
    return {
        "records": metadata,
        "n_correct": len(good),
        "n_wrong": len(wrong),
        "match": match,
        "removed": {k: list(v) for k, v in removed.items()},
        "lost_related": {
            a: [q for q in qs if metadata[q]["relation"] in REVIEWED]
            for a, qs in removed.items()
        },
        "messages": messages,
        "lengths": lengths,
    }


def summary(panel):
    def compact(v):
        return {"min": min(v), "median": median(v), "mean": mean(v), "max": max(v)}

    matched = [x for x in panel if x["match"]["count"]]
    distinct = lambda x: len({tuple(encode(z)) for z in x["messages"].values()})
    n = [distinct(x) for x in panel]
    return {
        "n": len(panel),
        "qids": len({x["current"] for x in panel}),
        "clusters": len({x["cluster"] for x in panel}),
        "images": sum(x["image"] for x in panel),
        "same_time": sum(x["strict"]["same_time"] for x in panel),
        "visible": sum(len(x["records"]) for x in panel),
        "counts": dict(Counter(f"{x['n_correct']}R_{x['n_wrong']}W" for x in panel)),
        "matched": len(matched),
        "same_count_removed": sum(x["match"]["count"] for x in matched),
        "reviewed_wrong_removed": {
            k: sum(bool(x["lost_related"][k]) for x in panel) for k in ("W", "Wm")
        },
        "reviewed_good_removed": sum(bool(x["lost_related"]["Rm"]) for x in panel),
        "mixed_records": sum(
            r["mixed_history"] for x in panel for r in x["records"].values()
        ),
        "gap_tokens": compact([x["match"]["length_gap"] for x in matched]),
        "gap_at_most_16": sum(x["match"]["length_gap"] <= 16 for x in matched),
        "gap_hours_per_pair": compact(
            [
                x["match"]["time_gap_seconds"] / x["match"]["count"] / 3600
                for x in matched
            ]
        ),
        "mean_tokens": {a: mean(x["lengths"][a] for x in panel) for a in ARMS},
        "original_first": dict(Counter(x["first_scope"] for x in panel)),
        "full_forwards": 2 * sum(n) + 3,
        "smoke_forwards": 2 * sum(n[:4]) + 3,
    }


def build():
    assert __debug__
    for path, h in PINS.items():
        assert d.sha(path) == h, path
    panel, base, dev, _ = original_panel()
    assert panel == d.rows(PROBE / "panel.jsonl")
    assert len(dev) == 140 and len(panel) == 128
    pairs = {(x["old"], x["current"]): x for x in d.rows(d.INDEX / "pairs.jsonl")}
    # Intervention decisions precede the join to natural draft labels and prior results.
    cases = []
    for old, item in zip(panel, base, strict=True):
        assert old["id"] == item["id"]
        # The original DK card parser only needs public messages.
        current = treatment(old, d.card(item), pairs)
        cases.append({**old, **current})
    pre = d.rows(d.ROOT / "check01/recheck.jsonl")
    for i, (x, p) in enumerate(zip(cases, pre, strict=True), 1):
        assert p["ordinal"] == i and p["qid"] == x["current"]
        assert (
            x["citation"].get("emitted") == p["emitted"]
            and p["allowed"] == x["allowed"]
        )
        assert set(p["visible"]) == set(x["records"])
        x["first_scope"] = p["first_scope"]
        x["neighbor"] = p["neighbor"]
        if p["first_scope"] == "visible_wrong":
            assert x["match"]["count"] and p["emitted"] in x["removed"]["W"]
            assert not x["records"][p["emitted"]]["mixed_history"]
    stats = summary(cases)
    assert stats["n"] == 128 and stats["matched"] == 93
    assert stats["counts"] == {
        "1R_0W": 25,
        "0R_1W": 1,
        "2R_0W": 9,
        "1R_1W": 28,
        "1R_2W": 18,
        "2R_1W": 33,
        "2R_2W": 14,
    }
    return cases, stats


def payload(cases):
    drafts = d.rows(d.DK / "draft01/result/draft.jsonl")
    material = []
    for x, raw in zip(cases, drafts, strict=True):
        assert x["id"] == raw["id"] and x["trajectory"] == raw["tokens"]
        assert encode(x["messages"]["public"]) == raw["prompt"]
        item = {
            k: x[k]
            for k in ("id", "messages", "choice", "citation", "trajectory", "lengths")
        }
        material.append(dict(item, archived_public=raw["prompt"]))
    return material
