"""Derive positions from the original strings, card and tokenizer before reading refs01."""

import json
import re
from collections import Counter, defaultdict
from statistics import median

from tokenizers import Tokenizer

from ..dk_teacher128.evidence import date, raw, result
from ..tutor_readout20 import TOK, read, rows, sha
from ..tutor_readout20.audit import prompt
from ..tutor_readout20.supervision import panel
from . import ANCHOR, PINS, REFS, ROLL
from .objective import validate_mask

CITE = re.compile(r"[\[【]\s*([0-9]+)\s*[\]】]")
FILLERS = frozenset("你我咱的了呢呀吧啊哦啦们在地得中也就着时，。！？：、")


def parse_card(x):
    head, records = x["public"][1]["content"].split("\n学情记录\n")
    current = re.fullmatch(r"\[([0-9]+)\]", head.splitlines()[1])[1]
    visible = json.loads(records.split("\n预测诊断")[0])["可引用历史"]

    def code(h):
        return re.fullmatch(r"\[([0-9]+)\]", h.splitlines()[0])[1]

    shown = {code(h) for h in visible}
    good = {code(h) for h in visible if result(h) == "正确"}
    assert current not in shown
    return current, shown, good


def history(x, full):
    cutoff = date(x["public"][1]["content"].split("\n学情记录\n")[0])
    blocks = re.split(
        r"(?m)(?=^\[[0-9]+\]\s*$)", full.split("### CURRENT QUESTION")[0]
    )[1:]
    assert len(blocks) == 199
    events = defaultdict(list)
    for i, h in enumerate(blocks, 1):
        when = date(h)
        assert when <= cutoff
        events[h.splitlines()[0].strip("[]")].append(
            {
                "position": i,
                "time": when,
                "answer": result(h),
                "when": "before" if when < cutoff else "equal",
            }
        )
    return cutoff, events


def locate(x, enc, gold):
    current, shown, good = parse_card(x)
    text = x["content"]
    encoded = enc.encode(text, add_special_tokens=False)
    assert encoded.ids + [151645] == gold and enc.decode(gold[:-1]) == text
    refs = []
    for m in CITE.finditer(text):
        num = m[1]
        a, b = m.span(1)
        # Decode prefixes on the actual CE gold IDs, independently of the offset map.
        starts = [
            i
            for i, t in enumerate(gold[:-1])
            if enc.decode([t]) == num[0] and enc.decode(gold[:i]) == text[:a]
        ]
        assert len(starts) == 1
        pos = list(range(starts[0], starts[0] + len(num)))
        assert all(
            enc.decode([gold[j]]) == text[a + k]
            and encoded.offsets[j] == (a + k, a + k + 1)
            for k, j in enumerate(pos)
        )
        assert enc.decode(gold[: pos[-1] + 1]) == text[:b]
        refs.append(
            {
                "qid": num,
                "offset": [a, b],
                "positions": pos,
                "digits": [gold[j] for j in pos],
                "outside": num != current and num not in shown,
            }
        )
    return (current, shown, good), refs, encoded.offsets


def nearest(pos, eligible):
    """Minimum total absolute displacement on a line, with stable leftmost tie breaks."""
    state = {0: (0, ())}
    for j in eligible:
        for n in range(min(len(pos), len(state)), 0, -1):
            cost, used = state[n - 1]
            option = (cost + abs(j - pos[n - 1]), used + (j,))
            if n not in state or option < state[n]:
                state[n] = option
    assert len(pos) in state
    return list(state[len(pos)][1])


def select(x, enc, gold, treatment):
    assert treatment in ("mask", "placebo")
    card, refs, offsets = locate(x, enc, gold)
    outside = [j for r in refs if r["outside"] for j in r["positions"]]
    text = x["content"]
    drop = outside.copy()
    if treatment == "placebo" and outside:
        eligible = [
            i
            for i, (a, b) in enumerate(offsets)
            if b == a + 1
            and text[a:b] in FILLERS
            and enc.decode([gold[i]]) == text[a:b]
        ]
        drop = nearest(outside, eligible)
    plan = {
        "id": x["id"],
        "treatment": treatment,
        "gold": gold,
        "outside": outside,
        "drop": drop,
        "offsets": [list(offsets[j]) for j in drop],
        "strings": [enc.decode([gold[j]]) for j in drop],
    }
    validate_mask(plan, gold, text, offsets)
    return plan, card, refs


def crosscheck(x, r, seq, card, refs, full):
    current, shown, good = card
    cut, events = history(x, full)
    assert (
        current == r["current"]
        and shown == set(r["visible"])
        and good == set(r["good"])
    )
    assert cut == r["cutoff"]
    assert {t["qid"] for t in refs if t["outside"]} == set(r["outside"])
    assert {t["qid"] for t in refs if t["qid"] != current} == set(r["ce_old"])
    for t, previous in zip(refs, r["refs"], strict=True):
        q = t["qid"]
        observed = events[q]
        prior = any(e["when"] == "before" for e in observed)
        label = (
            "current"
            if q == current
            else "visible_success"
            if q in good
            else "visible_other"
            if q in shown
            else "outside_earlier"
            if prior
            else "outside_tie"
            if observed
            else "missing"
        )
        for k in ("qid", "positions", "offset", "digits"):
            assert t[k] == previous[k], (k, t, previous)
        assert label == previous["category"] and observed == previous["events"]
        assert t["outside"] == (label.startswith("outside") or label == "missing")
        assert previous["gradient_norm"] == [
            seq["ce_gradient"][j] for j in t["positions"]
        ]
        t["category"] = label
    return refs


def prefix(gold, sample, j):
    # Are there logits for this target with identical conditioning on both branches?
    return j < len(sample) and sample[:j] == gold[:j]


def stats(plan, seq, refs):
    n = len(seq["gold"])
    old = [i for t in refs if t["category"] != "current" for i in t["positions"]]
    dropped = plan["drop"]
    outside = plan["outside"]
    sample = seq["tokens"]

    def mass(pos):
        return sum(seq["ce_gradient"][j] for j in pos)

    def matches(pos):
        return sum(prefix(seq["gold"], sample, j) for j in pos)

    return {
        "id": seq["id"],
        "n": n,
        "k": n - len(dropped),
        "masked": len(dropped),
        "old": len(old),
        "outside": len(outside),
        "all_mass": mass(range(n)),
        "old_mass": mass(old),
        "drop_mass": mass(dropped),
        "outside_mass": mass(outside),
        "old_prefix": matches(old),
        "outside_prefix": matches(outside),
        "outside_in_length": sum(j < len(sample) for j in outside),
        "dropped_prefix": matches(dropped),
        "scale": n / (n - len(dropped)),
    }


def derive(treatment):
    for f, h in PINS.items():
        assert sha(f) == h, f
    b = read(ANCHOR / "payload/bind.json")
    assert b["key"] == "b0" and b["method"] == "forward3" and b["smoke"]
    assert all(sha(ANCHOR / "payload" / n) == v for n, v in b["sha"].items())
    assert read(ANCHOR / "verified.json")["deterministic"]
    assert all(
        sha(ANCHOR / n) == v for n, v in read(ANCHOR / "returned.json")["files"].items()
    )
    fit, dev, manifest = panel()
    people = {
        d["sample_id"]: d["messages"][1]["content"]
        for d in rows(raw / "sft_legacy.jsonl")
    }
    enc = Tokenizer.from_file(str(TOK))
    plans, details, distances = [], [], []
    categories = defaultdict(Counter)
    groups = Counter()
    for i, (x, s, r) in enumerate(
        zip(fit, rows(ROLL), rows(REFS / "references.jsonl"), strict=True), 1
    ):
        assert i == r["ordinal"] and x["id"] == s["id"] == r["id"]
        assert s["keep"] == [1] * len(s["gold"]) and len(s["ce_gradient"]) == len(
            s["gold"]
        )
        assert (
            prompt(enc, x["public"]) == s["prompt"]
            and prompt(enc, x["teacher"]) == s["teacher"]
        )
        plan, card, refs = select(x, enc, s["gold"], treatment)
        crosscheck(x, r, s, card, refs, people[x["id"]])
        groups[r["outside_group"]] += 1
        for key in {q["category"] for q in refs}:
            mentions = [q for q in refs if q["category"] == key]
            categories[key].update(
                people=1,
                mentions=len(mentions),
                digits=sum(len(q["digits"]) for q in mentions),
            )
        plans.append(plan)
        distances.extend(
            abs(a - b) for a, b in zip(plan["outside"], plan["drop"], strict=True)
        )
        details.append(
            dict(
                **stats(plan, s, refs),
                ordinal=i,
                current=card[0],
                visible=sorted(card[1]),
                refs=refs,
            )
        )
    totals = {
        key: sum(d[key] for d in details)
        for key in (
            "n",
            "k",
            "masked",
            "old",
            "outside",
            "all_mass",
            "old_mass",
            "drop_mass",
            "outside_mass",
            "old_prefix",
            "outside_prefix",
            "outside_in_length",
            "dropped_prefix",
        )
    }
    assert (
        totals["n"] == 22012
        and totals["masked"] == totals["outside"] == 275
        and totals["old"] == 508
    )
    assert sum(bool(p["drop"]) for p in plans) == 62
    assert all(len(p["drop"]) == len(p["outside"]) for p in plans)
    summary = {
        "panel": manifest,
        "treatment": treatment,
        "scope": "all 128 joint01 historical CE targets, not model effects",
        "groups": groups,
        "categories": categories,
        "affected": 62,
        "totals": totals,
        "fraction": totals["masked"] / totals["n"],
        "outside_gradient_share_old": totals["outside_mass"] / totals["old_mass"],
        "outside_gradient_share_all": totals["outside_mass"] / totals["all_mass"],
        "drop_gradient_share_all": totals["drop_mass"] / totals["all_mass"],
        "max_scale": max(d["scale"] for d in details),
        "displacement": {
            "median": median(distances),
            "mean": sum(distances) / len(distances),
            "maximum": max(distances),
        },
        "api": 0,
    }
    return plans, details, summary, dev
