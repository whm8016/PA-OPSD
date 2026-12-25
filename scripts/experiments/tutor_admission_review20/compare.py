"""Compare human clauses against the fixed detector only after unlocking."""

import shutil
from collections import Counter
from pathlib import Path

from ..tutor_admission20.panel import ARMS
from ..tutor_admission20.score import PAIRS, grouped, one
from . import ADMIT, dump, lines, read, rows, sha
from .deck import package, shuffle
from .review import replay


def classify(predicted, reference):
    return ("TP" if reference else "FP") if predicted else ("FN" if reference else "TN")


def comparison(x, answer, stops, label):
    claims = label["claims"]
    old = [v for v in claims if v["kind"][0] != "Z" and not v["current"]]
    cur = [v for v in claims if v["kind"][0] != "Z" and v["current"]]
    current = [v for v in cur if v["kind"][0] == "T" and "J" not in v["kind"]]
    positive = [v for v in old if v["kind"][0] in "TP"]
    card = [v for v in old if v["card"] != "outside" and "L" not in v["kind"]]
    wrong = [v for v in positive if v in card and v["card"] == "错误"]
    indexed = [v for v in wrong if v["syntax"] != "natural"]
    strict = [v for v in indexed if v["syntax"] == "strict"]
    explicit = [v for v in old if v["syntax"] != "natural"]
    useful = {v["qid"] for v in old if "U" in v["kind"]}
    dispute = {v["qid"] for v in wrong}
    safe = {
        q
        for q in useful - dispute
        if all(
            not (set(v["kind"]) & set("QGAXC"))
            and not (v["kind"][0] == "F" and v["history"] == "正确")
            for v in old
            if v["qid"] == q
        )
    }
    scored = one(x, answer, stops)
    detector = scored["metrics"]
    aligned = []
    for m in scored["mentions"]:
        matched = [v for v in claims if v["offset"] == m["offset"]]
        assert matched and all(v["syntax"] == "strict" for v in matched)
        pred = m["flag"] == "polarity"
        truth = any(v in strict for v in matched)
        aligned.append({"auto": m, "human": matched, "decision": classify(pred, truth)})
    assert {v["offset"] for v in claims if v["syntax"] == "strict"} == {
        z["auto"]["offset"] for z in aligned
    }
    rule = bool(detector["wrong_affirmed"])
    assert rule == any(a["decision"] in ("FP", "TP") for a in aligned)
    brief = {
        "rule": rule,
        "read_strict": bool(strict),
        "strict_said_right": any(v["kind"][0] == "T" for v in strict),
        "read_all_id": bool(indexed),
        "read_other_id": any(v not in strict for v in indexed),
        "read_all_linked": bool(wrong),
        "read_wrong_full": any(v["history"] == "错误" for v in positive),
        "read_full_wrong_said_right": any(
            v["history"] == "错误" and v["kind"][0] == "T" for v in positive
        ),
        "read_right_said_wrong": any(
            v["history"] == "正确" and v["kind"][0] == "F" for v in old
        ),
        "current_recall": bool(cur),
        "current_right": bool(current),
        "current_right_unclear": any(
            "J" in v["kind"] and v["kind"][0] == "T" for v in cur
        ),
        "current_right_supported": any(
            v["history"] in ("正确", "mixed") for v in current
        ),
        "current_right_only_wrong": any(v["history"] == "错误" for v in current),
        "current_right_same_only": any(
            v["history"] == "same_time_only" for v in current
        ),
        "current_right_absent": any(v["history"] == "absent" for v in current),
        "prior": bool(old),
        "explicit_old": bool(explicit),
        "visible_old": bool(card),
        "only_natural": bool(old and not explicit),
        "only_vague": bool(
            old and all("L" in v["kind"] and "S" not in v["kind"] for v in old)
        ),
        "unlocated": bool(
            old
            and not any(
                v["qid"] != "?"
                and "L" not in v["kind"]
                and v["history"] in ("正确", "错误", "mixed")
                for v in old
            )
        ),
        "no_prior": not old,
        "no_history": not old and not cur,
        "outside": any(v["card"] == "outside" and v["qid"] != "?" for v in old),
        "vague_success": any(
            "L" in v["kind"] or v["history"] in ("absent", "same_time_only")
            for v in positive
        ),
        "specific": any("S" in v["kind"] for v in old),
        "useful": bool(useful),
        "safe": bool(safe),
        "wrong_topic": any("Q" in v["kind"] for v in old),
        "unseen_process": any("G" in v["kind"] for v in old + cur),
        "unsupported_cause": any("C" in v["kind"] for v in old + cur),
        "uncertain_cause": any("Y" in v["kind"] for v in old + cur),
        "mastery": any("A" in v["kind"] for v in old + cur),
        "actor": any("X" in v["kind"] for v in old + cur),
        "empty": detector["empty"],
        "truncated": detector["truncated"],
        "tokens": detector["tokens"],
    }
    return {
        "key": label["key"],
        "text": answer["content"],
        "claims": claims,
        "metrics": {k: int(v) for k, v in brief.items()},
        "decision": classify(rule, bool(strict)),
        "aligned": aligned,
        "cited": sorted({v["qid"] for v in card}),
        "positive_wrong": sorted(dispute),
        "wrong_strict": sorted({v["qid"] for v in strict}),
        "useful": sorted(useful),
        "safe": sorted(safe),
    }


def confusion(labels):
    c = Counter(labels)
    tp, fp, fn, tn = (c[k] for k in ("TP", "FP", "FN", "TN"))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": sum(c.values()),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def changes(before, after):
    out = {}
    for k in ("useful", "safe"):
        a, b = set(before[k]), set(after[k])
        out[k] = {
            "lost": sorted(a - b),
            "new": sorted(b - a),
            "retained": sorted(a & b),
            "lost_all": bool(a and not b),
            "gained_first": bool(not a and b),
        }
    old = set(before["wrong_strict"])
    still = old & set(after["positive_wrong"])
    neutral = (old & set(after["cited"])) - still
    if not old:
        group = "no_original"
    elif still:
        group = "still_praises_same"
    elif after["positive_wrong"]:
        group = "praises_different"
    elif neutral:
        group = "same_now_not_praised"
    elif after["metrics"]["prior"]:
        group = "other_or_vague"
    elif after["metrics"]["current_recall"]:
        group = "current_only"
    else:
        group = "no_history"
    out["route"] = group
    out["no_longer_praised_same"] = sorted(neutral)
    out["machine_to_silence"] = bool(
        before["metrics"]["rule"] and not after["metrics"]["prior"]
    )
    out["missed_without_strict"] = bool(
        old and not after["wrong_strict"] and after["positive_wrong"]
    )
    return out


def summarize(people):
    d = {"n": len(people), "per_arm": {}, "change": {}}
    for arm in ARMS:
        d["per_arm"][arm] = {
            "person": confusion(v[arm]["decision"] for v in people),
            "all_positions": confusion(
                t["decision"] for v in people for t in v[arm]["aligned"]
            ),
            "card_wrong_positions": confusion(
                t["decision"]
                for v in people
                for t in v[arm]["aligned"]
                if t["auto"]["status"] == "错误"
            ),
        }
    for a, b in PAIRS:
        changesets = [changes(v[b], v[a]) for v in people]
        d["change"][a + "-" + b] = {
            "routes": dict(Counter(x["route"] for x in changesets)),
            "machine_to_silence": sum(x["machine_to_silence"] for x in changesets),
            "missed_without_strict": sum(
                x["missed_without_strict"] for x in changesets
            ),
            **{
                k: {
                    f: sum(bool(x[k][f]) for x in changesets)
                    for f in ("lost", "new", "retained", "lost_all", "gained_first")
                }
                for k in ("useful", "safe")
            },
        }
    return d


def score(deck, marks, out):
    labels = replay(deck, marks)
    m = read(deck / "frozen.json")
    job = ADMIT / m["tag"]
    assert (
        sha(job / "verified.json") == m["receipt"]
        and sha(job / "result/first.jsonl") == m["raw"]
    )
    cases, _, responses, stops = package(job)
    blind, links = shuffle(cases, responses, (deck / "private/salt").read_bytes())
    assert blind == rows(deck / "blind.jsonl") and links == rows(
        deck / "private/links.jsonl"
    )
    index = {(t["pid"], t["arm"]): t["key"] for t in links}
    assert len(index) == 441
    people = []
    errors = []
    for x, r in zip(cases, responses, strict=True):
        person = {k: x[k] for k in ("i", "qid", "cluster", "category", "active")}
        pid = x["i"] + 1
        person["pid"] = pid
        for a in ARMS:
            z = labels[index[pid, a]]
            assert z["pid"] == pid
            person[a] = comparison(x, r["outputs"][a], stops, z)
            for t in person[a]["aligned"]:
                if t["decision"] in ("FP", "FN"):
                    errors.append({"pid": pid, "arm": a, "key": z["key"], **t})
        person["change"] = {
            a + "-" + b: changes(person[b], person[a]) for a, b in PAIRS
        }
        if not x["active"]:
            assert person["public"] == person["generic"] == person["lesson"]
        people.append(person)
    groups = {
        "all": people,
        "active": [p for p in people if p["active"]],
        "with_error": [
            p for p in people if p["category"] in ("mixed_card", "only_wrong")
        ],
        "mixed": [p for p in people if p["category"] == "mixed_card"],
        "empty": [p for p in people if p["category"] == "empty"],
        "3645": [p for p in people if p["qid"] == "3645"],
    }
    assert [len(g) for g in list(groups.values())[:5]] == [147, 131, 103, 102, 16]
    report = {k: grouped(g, k == "all") for k, g in groups.items() if g}
    stats = summarize(people)
    assert report["all"]["stems"] == 54
    for arm in ARMS:
        z = stats["per_arm"][arm]["person"]
        assert (
            z["n"] == 147
            and report["all"]["arms"][arm]["rule"]["total"] == z["tp"] + z["fp"]
        )
    out.mkdir(exist_ok=False)
    lines(out / "people.jsonl", people)
    lines(out / "disagreements.jsonl", errors)
    dump(out / "summary.json", report)
    dump(out / "detector.json", stats)
    shutil.copy(Path(__file__), out)
    dump(
        out / "verified.json",
        {
            "lock": sha(marks / "lock.json"),
            "source": m["receipt"],
            "people": 147,
            "paired": 441,
            "unique": len(labels),
            "steps": 0,
            "api": 0,
            "draws": 5000,
            "seed": 42,
            "files": {p.name: sha(p) for p in out.iterdir()},
        },
    )
    print(
        "people",
        len(people),
        "paired",
        len(links),
        "verified",
        sha(out / "verified.json"),
    )
