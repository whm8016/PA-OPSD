"""Exploratory check for neighboring exercise numbers, including unused valid ones."""

from collections import Counter

from . import DEV, OFFICIAL, PINS, dump, lines, qid, rows, sha
from .history import REF, index, scope, state
from .review import collect, contrast, use

KINDS = ("card", "earlier_off_card", "same_time_only", "not_seen")
METRICS = (
    "cited",
    "cited_card",
    "cited_earlier_off_card",
    "cited_same_time_only",
    "cited_not_seen",
    "cited_any_prior",
    "cited_off_card",
    "cited_no_prior",
    "cited_off_card_minus",
    "cited_off_card_plus",
    "other_off_card",
    "any_off_card",
)


def prepare(q, events):
    """Reference status is independent of whether any model mentions the number."""
    sources = {k: index(events[k]) for k in ("visible", "prior", "same")}
    facts = {}
    for step in (-1, 1):
        key = str(int(q) + step)
        card = sources["visible"].get(key, [])
        prior = sources["prior"].get(key, [])
        same = sources["same"].get(key, [])
        assert all(v in prior for v in card)
        kind = (
            "card"
            if card
            else "earlier_off_card"
            if prior
            else "same_time_only"
            if same
            else "not_seen"
        )
        facts[key] = {
            "step": step,
            "kind": kind,
            "card": card,
            "prior": prior,
            "same": same,
            "state": state(prior),
            "card_state": state(card),
        }
    return facts


def classify(person, facts):
    """Count each ID once per status. Two different IDs can have different statuses."""
    q, text = person["q"], person["content"]
    assert set(facts) == {str(int(q) - 1), str(int(q) + 1)}
    raw = [m for m in REF.finditer(text) if m[1] != q]
    assert all(str(int(m[1])) == m[1] for m in raw), (
        "noncanonical number requires separate review"
    )
    assert [(m[1], m.start(), m.end()) for m in raw] == [
        (m["number"], m["start"], m["end"]) for m in person["mentions"]
    ]
    ids = {m[1] for m in raw}
    assert ids == set(person["refs"])
    cited = ids & set(facts)
    outside = set(person["old"]["outside"])
    assert outside == {k for k, r in person["refs"].items() if not r["card"]}
    assert bool(outside) == person["flags"]["outside"]
    for k in cited:
        assert {
            key: facts[k][key]
            for key in ("card", "prior", "same", "state", "card_state")
        } == person["refs"][k]
        assert (k in outside) == (facts[k]["kind"] != "card")
    kinds = {facts[k]["kind"] for k in cited}
    off = outside & cited
    metric = {
        "cited": bool(cited),
        **{"cited_" + kind: kind in kinds for kind in KINDS},
        "cited_any_prior": any(facts[k]["prior"] for k in cited),
        "cited_off_card": bool(off),
        "cited_no_prior": any(not facts[k]["prior"] for k in cited),
        "cited_off_card_minus": str(int(q) - 1) in off,
        "cited_off_card_plus": str(int(q) + 1) in off,
        "other_off_card": bool(outside - cited),
        "any_off_card": bool(outside),
    }
    assert tuple(metric) == METRICS
    return {
        "metric": metric,
        "cited": sorted(cited, key=int),
        "off_card": sorted(off, key=int),
        "other_off_card": sorted(outside - cited, key=int),
        "quotes": [m for m in person["mentions"] if m["number"] in cited],
    }


def run(out, stages, *contrasts):
    assert all(sha(p) == PINS[p] for p in (DEV, OFFICIAL))
    bags = collect(stages)
    panel = []
    for i, (x, o) in enumerate(zip(rows(DEV), rows(OFFICIAL), strict=True), 1):
        events = scope(x, o)
        facts = prepare(qid(x), events)
        panel.append({"i": i, "id": x["id"], "q": qid(x), "facts": facts})
    assert len(panel) == 140
    lines(out / "opportunities.jsonl", panel)
    avail = {
        kind: sum(any(v["kind"] == kind for v in a["facts"].values()) for a in panel)
        for kind in KINDS
    }
    avail["any_prior"] = sum(
        any(v["prior"] for v in a["facts"].values()) for a in panel
    )
    avail["any_record"] = sum(
        any(v["prior"] or v["same"] for v in a["facts"].values()) for a in panel
    )
    summary = {
        "exploratory": True,
        "formal_content": False,
        "api": 0,
        "n": len(panel),
        "source": {str(f): PINS[f] for f in (DEV, OFFICIAL)},
        "audit": {s: sha(use(s, "samples.jsonl")) for s in stages.split(",")},
        "opportunities_people": avail,
        "opportunities_ids": dict(
            Counter(v["kind"] for a in panel for v in a["facts"].values())
        ),
        "groups": {},
        "contrasts": {},
        "seed": 42,
        "draws": 20000,
    }
    results = {}
    for group, records in bags.items():
        evidence = []
        counts = Counter()
        for a, b in zip(panel, records, strict=True):
            assert all(a[k] == b[k] for k in ("i", "id", "q"))
            entry = classify(b, a["facts"])
            counts.update(a["facts"][k]["kind"] for k in entry["cited"])
            evidence.append(
                dict(i=a["i"], id=a["id"], q=a["q"], group=group, key=b["key"], **entry)
            )
        results[group] = evidence
        flags = {k: sum(v["metric"][k] for v in evidence) for k in METRICS}
        assert all(flags["cited_" + k] <= avail[k] for k in KINDS)
        summary["groups"][group] = {
            "n": len(evidence),
            "people": flags,
            "unique_person_number": dict(counts),
        }
    changes = []
    for pair in contrasts:
        after, before = pair.split("-")
        a, b = results[after], results[before]
        summary["contrasts"][pair] = {k: contrast(b, a, k) for k in METRICS}
        for x, y in zip(b, a, strict=True):
            if x["cited"] != y["cited"] or x["other_off_card"] != y["other_off_card"]:
                changes.append(
                    {
                        "contrast": pair,
                        "i": x["i"],
                        "q": x["q"],
                        "id": x["id"],
                        "before": x,
                        "after": y,
                        "facts": panel[x["i"] - 1]["facts"],
                    }
                )
    lines(out / "citations.jsonl", [x for arm in results.values() for x in arm])
    lines(out / "changed.jsonl", changes)
    dump(out / "summary.json", summary)
    print("opportunities", avail)
    for g, entry in summary["groups"].items():
        print(g, entry["people"])
