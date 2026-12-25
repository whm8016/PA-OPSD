"""After immutable rank lock, join actual Content references and prior event outcomes."""

import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime

from ..dk_teacher128 import O, dump, lines, read, rows, sha
from . import CARDS, METHODS, RAW, SPLITS, SRC, STATIC
from .ranking import load_projected, parse_history

ARCH = O / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
GOLD = ARCH / "gold.jsonl"
GOLD_SHA = "9bcc08c3085372c139f58184d79e2d440e9f62220df8ff5393edbf1e39151e50"
CITE = re.compile(r"[\[【]\s*([0-9]+)\s*[\]】]")


def references(split, ids):
    if split == "fit":
        data = {x["id"]: x["content"] for x in rows(CARDS[split])}
        with RAW["fit"].open(encoding="utf8") as f:
            for line in f:
                uid, _ = json.JSONDecoder().raw_decode(line, len('{"sample_id": '))
                if uid not in ids:
                    continue
                assistant = json.loads(line)["messages"][2]
                assert (
                    assistant["role"] == "assistant"
                    and json.loads(assistant["content"])["content"] == data[uid]
                )
    else:
        assert sha(GOLD) == GOLD_SHA
        assert (
            sha(ARCH / "manifest.json")
            == "4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861"
        )
        m = read(ARCH / "manifest.json")
        assert m["upstream_commit"] == "ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
        data = {x["_key"]: x["content"] for x in rows(GOLD)}
        assert list(data) == m["ids"]
    assert len(data) == len(ids) and set(data) == ids
    return data


def outcome(events):
    if not events:
        return "unavailable"
    values = {e["outcome"] for e in events}
    if values == {"正确"}:
        return "right_only"
    if values == {"错误"}:
        return "wrong_only"
    assert values == {"正确", "错误"}
    return "mixed"


def inspect(x, raw, body, table):
    now, h = parse_history(raw)
    cut = datetime.fromisoformat(x["cutoff"])
    assert now.startswith("[" + x["current"] + "]\n")
    before = defaultdict(list)
    simultaneous = defaultdict(list)
    freq = Counter()
    for pos, (q, _, t, y) in enumerate(h, 1):
        freq[q] += 1
        time = datetime.fromisoformat(t)
        row = {"position": pos, "time": t, "outcome": y}
        if time < cut:
            before[q].append(row)
        elif time == cut:
            simultaneous[q].append(row)
        else:
            raise AssertionError("Unanticipated future record")
    card = set(x["visible"])
    pool = set(x["candidates"])
    assert pool == set(before) - card - {x["current"]}
    refs = set(CITE.findall(body)) - {x["current"]}
    seen = card & refs
    older = pool & refs
    tied = (refs - seen - older) & simultaneous.keys()
    absent = refs - seen - older - tied
    old_unique = {q for q in seen | older if freq[q] == 1}
    info = {}
    near = {}
    for q in sorted(refs):
        prior = before.get(q, [])
        tie = simultaneous.get(q, [])
        info[q] = {
            "prior": prior,
            "same_time": tie,
            "prior_status": outcome(prior),
            "all_count": freq[q],
        }
        if q in seen or q not in table:
            continue
        alt = []
        for z in sorted(card | pool):
            if z == q or table[q]["cluster"] != table[z]["cluster"]:
                continue
            alt.append(
                {
                    "qid": z,
                    "visible": z in card,
                    "prior": before[z],
                    "outcome": outcome(before[z]),
                    "images": table[q]["has_image"] or table[z]["has_image"],
                    "cluster": table[q]["cluster"],
                }
            )
        if alt:
            near[q] = alt
    tests = {}
    for method in METHODS:
        result = []
        for q in x["ranking"][method][:2]:
            a = x["candidates"][q]
            latest = max(
                before[q],
                key=lambda v: (datetime.fromisoformat(v["time"]), -v["position"]),
            )
            assert a["position"] == latest["position"]
            result.append(
                {
                    "id": q,
                    "chosen": latest,
                    "all_prior": before[q],
                    "status": outcome(before[q]),
                    "exact": q in older,
                    "score": a,
                }
            )
        tests[method] = result
    baseline_shell = sorted(
        {
            q
            for q in card | pool
            if q != x["current"]
            and table[q]["cluster"] == table[x["current"]]["cluster"]
        }
    )
    return {
        "id": x["id"],
        "ordinal": x["ordinal"],
        "current": x["current"],
        "cutoff": x["cutoff"],
        "card": sorted(card),
        "refs": sorted(refs),
        "info": info,
        "visible": sorted(seen),
        "older": sorted(older),
        "tie_only": sorted(tied),
        "missing": sorted(absent),
        "any_singleton": bool(old_unique),
        "visible_singleton": bool(old_unique & card),
        "near": near,
        "same_current_cluster": baseline_shell,
        "top": tests,
    }


def baseline(group):
    p = Counter()
    events = Counter()
    for row in group:
        refs, vis, past, tie, absent = [
            set(row[k]) for k in ("refs", "visible", "older", "tie_only", "missing")
        ]
        assert refs == vis | past | tie | absent and sum(
            map(len, (vis, past, tie, absent))
        ) == len(refs)
        unseen = refs - vis
        p.update(
            {
                "all": 1,
                "has_reference": bool(refs),
                "no_reference": not refs,
                "card_any": bool(vis),
                "card_all": bool(refs) and not unseen,
                "off_card": bool(unseen),
                "off_card_past": bool(past),
                "past_only": bool(past) and past == unseen,
                "tie_only": bool(tie) and tie == unseen,
                "past_and_tie": bool(past and tie),
                "has_a_tie_only_id": bool(tie),
                "unavailable": bool(absent),
                "already_partial_and_past": bool(past and vis),
                "past_for_first_hit": bool(past) and not vis,
                "unbounded_any": bool(vis | past),
                "unbounded_all": bool(refs) and not (tie | absent),
                "unique_strict": row["any_singleton"],
                "unique_visible": row["visible_singleton"],
                "other_prior_in_current_cluster": bool(row["same_current_cluster"]),
            }
        )
        events.update(
            {
                "reference_ids": len(refs),
                "card": len(vis),
                "off_card": len(unseen),
                "past": len(past),
                "tie_only": len(tie),
                "missing": len(absent),
                "maximum": len(vis | past),
            }
        )
        for budget in (1, 2):
            events["new_ceiling_" + str(budget)] += min(budget, len(past))
            p["all_ceiling_" + str(budget)] += int(
                bool(refs) and not (tie | absent) and len(past) <= budget
            )
    return {"people": dict(p), "person_qid": dict(events)}


def hit(row, method, k):
    prior = set(row["older"])
    given = set(row["visible"])
    chosen = row["top"][method][:k]
    correct = {z["id"] for z in chosen if z["exact"]}
    assert correct == prior.intersection(z["id"] for z in chosen)
    return {
        "new_exact": sorted(correct),
        "any_new": bool(correct),
        "first_hit": bool(correct and not given),
        "any": bool(correct | given),
        "all": bool(row["refs"]) and set(row["refs"]) == given | correct,
        "all_past_added": bool(prior) and prior <= correct,
        "right_only_exact": sum(
            z["exact"] and z["status"] == "right_only" for z in chosen
        ),
        "ids": len(correct),
        "n": len(chosen),
        "status": [v["status"] for v in chosen],
    }


def profile(group, method, k):
    hits = [hit(x, method, k) for x in group]
    return {
        **{
            key: sum(h[key] for h in hits)
            for key in (
                "any_new",
                "first_hit",
                "any",
                "all",
                "all_past_added",
                "right_only_exact",
                "ids",
                "n",
            )
        },
        "status": dict(Counter(s for h in hits for s in h["status"])),
        "gained_ordinals": [
            x["ordinal"] for x, h in zip(group, hits, strict=True) if h["any_new"]
        ],
        "first_ordinals": [
            x["ordinal"] for x, h in zip(group, hits, strict=True) if h["first_hit"]
        ],
    }


def near_summary(group):
    variants = {}
    for view in ("same_cluster", "text_cluster", "text_cluster_prior_right_only"):
        total = Counter()
        for x in group:
            pairs = {
                (ref, z["qid"])
                for ref, alts in x["near"].items()
                for z in alts
                if (view == "same_cluster" or not z["images"])
                and (
                    view != "text_cluster_prior_right_only"
                    or z["outcome"] == "right_only"
                )
            }
            existing = {r for r, z in pairs if z in x["card"]}
            possible = {r for r, _ in pairs}
            total.update(
                {
                    "any": bool(pairs),
                    "card": bool(existing),
                    "new_possible": bool(possible - existing),
                    "for_strict_past": bool(possible.intersection(x["older"])),
                    "for_tied": bool(possible.intersection(x["tie_only"])),
                }
            )
            for name in METHODS:
                for k in (1, 2):
                    selected = {z["id"] for z in x["top"][name][:k]}
                    extra = {r for r, z in pairs if z in selected} - existing - selected
                    total[f"{name}_{k}"] += bool(extra)
        variants[view] = dict(total)
    return variants


def summaries(group):
    by = {name: {str(k): profile(group, name, k) for k in (1, 2)} for name in METHODS}
    changes = {}
    for k in ("1", "2"):
        old = set(by["alternating"][k]["gained_ordinals"])
        new = set(by["formula"][k]["gained_ordinals"])
        changes[k] = {"gains": sorted(new - old), "losses": sorted(old - new)}
    return {
        "base": baseline(group),
        "methods": by,
        "near_reference": near_summary(group),
        "formula_vs_alternating": changes,
        "strict_off_card_status": dict(
            Counter(x["info"][q]["prior_status"] for x in group for q in x["older"])
        ),
    }


def run(dest, rank, data, recheck):
    shutil.copyfile(SRC / "scoring.py", dest / "scoring.py")
    all_items = {
        x["question_id"]: {"cluster": x["cluster"], "has_image": x["has_image"]}
        for x in rows(STATIC)
    }
    summary = {}
    for split in SPLITS:
        ordered = data[split]
        texts = references(split, {r["id"] for r in ordered})
        originals = {u: raw for u, raw, _ in load_projected(split)}
        sample = [
            inspect(x, originals[x["id"]], texts[x["id"]], all_items) for x in ordered
        ]
        summary[split] = summaries(sample)
        lines(dest / (split + ".jsonl"), sample)
        if recheck is not None:
            assert sample == rows(recheck / (split + ".jsonl"))
        print(split, summary[split]["base"], flush=True)
    dump(dest / "summary.json", summary)
    if recheck is not None:
        assert summary == read(recheck / "summary.json")
    dump(
        dest / "verified.json",
        {
            "date": datetime.now().astimezone().isoformat(),
            "passed": True,
            "rank_sha": sha(rank / "frozen.json"),
            "fit": sha(CARDS["fit"]),
            "dev": GOLD_SHA,
            "rank": rank.name,
            "prior_scoring": recheck.name if recheck else None,
            "counts": {"fit": 128, "dev": 140, "api": 0, "training": 0, "gpu": 0},
            "files": {
                p.name: sha(p) for p in dest.iterdir() if p.name != "status.jsonl"
            },
        },
    )
