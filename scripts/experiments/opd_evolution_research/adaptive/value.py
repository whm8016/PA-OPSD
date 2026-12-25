"""Estimate prompt utility only on gate. Lock the decision before any training or confirmation."""

import math
from collections import defaultdict
from statistics import fmean

from ..common import hashstr
from .induction import applies
from .policy import KEYS, add, delta, matched, quality


def stratum(x):
    # Pre-specified public state. No reference, scores or model reply can change the route.
    if "mixed" in x["tags"]:
        return "mixed"
    if "correct" in x["tags"]:
        return "only_success"
    if "wrong" in x["tags"]:
        return "only_failure"
    return "empty"


def valid(g):
    return (
        isinstance(g, dict)
        and set(g) == set(KEYS)
        and all(
            type(u) in (int, float) and 1 <= u <= 5 and math.isfinite(u)
            for u in g.values()
        )
    )


def estimate(xs, grades, risk):
    """Equal stem mass. Leave out each whole stem; tolerance of one influential stem is not a CI."""
    n = len(xs)
    k = len({x["cluster"] for x in xs})
    result = dict(n=n, clusters=k, weight=0.0)
    if not n:
        return dict(result, reason="empty")
    if any(not valid(grades.get((a, x["idx"]))) for x in xs for a in "PEC"):
        return dict(result, reason="incomplete_grades")
    scores = {}
    for a in ("P", "C"):
        by_stem = defaultdict(list)
        for x in xs:
            i = x["idx"]
            by_stem[x["cluster"]].append(
                quality(grades["E", i]) - quality(grades[a, i])
            )
        gains = [fmean(vals) for vals in by_stem.values()]
        lower = min((math.fsum(gains) - u) / (k - 1) for u in gains) if k > 1 else None
        scores[a] = dict(
            stem_mean=fmean(gains),
            leave_one_out_min=lower,
            paired=delta(xs, grades, "E", a),
        )
    result["contrasts"] = scores
    if any(risk.get(x["idx"]) is not False for x in xs):
        return dict(result, reason="risk_or_unknown")
    if k < 3:
        return dict(result, reason="insufficient_stems")
    margin = min(v["leave_one_out_min"] for v in scores.values())
    # One quality point is the fixed half-weight scale. No gradients through this estimate.
    if margin <= 0 or min(v["paired"]["mean"] for v in scores.values()) <= 0:
        return dict(result, reason="weak_or_unstable")
    return dict(result, reason="positive", weight=margin / (1 + margin))


def evaluate(xs, c, grades, risk):
    assert len(set(x["idx"] for x in xs)) == len(xs)
    hits = [x for x in xs if applies(x, c)]
    strata = {
        k: estimate([x for x in hits if stratum(x) == k], grades, risk)
        for k in ("mixed", "only_success", "only_failure", "empty")
    }
    return dict(
        uid=c["uid"],
        n=len(xs),
        matched=len(hits),
        overall=estimate(hits, grades, risk),
        strata=strata,
        positive=[k for k, v in strata.items() if v["weight"] > 0],
    )


def choose(x, bank):
    matches = []
    for c, report in bank:
        assert c["uid"] == report["uid"]
        if applies(x, c):
            weight = report["strata"][stratum(x)]["weight"]
            assert 0 <= weight <= 1
            if weight > 0:
                matches.append((weight, c))
    # Tie break in the declared order (topic, strategy, principle).
    return max(matches, key=lambda z: z[0], default=(0.0, None))


def task(x, bank, training=False):
    w, c = choose(x, bank)
    prompts = {"P": add(x, None)}
    if c:
        prompts["E"], prompts["C"] = matched(x, c)
        if training:
            prompts["U"] = prompts["E"]
    result = dict(idx=x["idx"], q=x["q"], prompts=prompts)
    if training:
        if not c:
            raise ValueError("unvalidated training sample")
        result["mix"] = {"E": w, "C": w, "U": 1.0}
    return result


def select(xs, bank):
    """Keep whole batches and maximize diversity without looking at any output."""
    by_stem = defaultdict(list)
    for x in xs:
        if choose(x, bank)[1]:
            by_stem[x["cluster"]].append(x)
    order = sorted(
        (i, hashstr("learn42:" + x["id"]), x)
        for vs in by_stem.values()
        for i, x in enumerate(vs)
    )
    return [x for _, _, x in order[: len(order) // 4 * 4]]
