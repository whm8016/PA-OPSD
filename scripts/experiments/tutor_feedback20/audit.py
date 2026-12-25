"""Check actual sampled positions, evidence and paired teacher estimates locally."""

import math
from statistics import fmean

from . import lines, rows
from .core import ARMS, CHOICES, digest, routing
from .panel import LocalTokenizer


def validate_slot(ev, loc):
    if loc is None:
        assert ev is None
        return
    assert set(ev["alternatives"]) == set(loc["alternative"])
    assert 0 < ev["winner"] + 1 <= 152064 and ev["winner"] == ev["top5"][0]
    assert len(set(ev["top5"])) == 5
    expected = math.fsum(math.exp(ev["fine_log"][str(k)]) for k in loc["good"])
    sampled = math.exp(ev["fine_log"][str(loc["sample"])])
    assert abs(ev["p_next"] - expected) < 2e-6
    assert abs(ev["p_sample"] - sampled) < 2e-6
    assert abs(ev["p_actual_id"] - math.exp(ev["actual_log"])) < 1e-9
    assert (
        abs(ev["p_id"] - math.fsum(math.exp(q) for q in ev["alternatives"].values()))
        < 1e-9
    )
    assert all(
        0 <= ev[k] <= 1.00001 for k in ("p_next", "p_sample", "p_id", "p_actual_id")
    )


def bootstrap(values, qids):
    import numpy as np

    order = list(dict.fromkeys(qids))
    if not values or len(order) < 2:
        return None
    totals = np.array(
        [sum(v for v, q in zip(values, qids, strict=True) if q == k) for k in order]
    )
    ns = np.array([qids.count(k) for k in order])
    idx = np.random.default_rng(42).integers(len(order), size=(20000, len(order)))
    avgs = totals[idx].sum(1) / ns[idx].sum(1)
    return np.percentile(avgs, [2.5, 97.5]).tolist()


def paired(data, variant, metric, denominator, full=False, baseline="baseline"):
    if not data:
        return {"n": 0}
    first = [r[baseline][metric] for r in data]
    second = [r[variant][metric] for r in data]
    delta = [b - a for a, b in zip(first, second, strict=True)]
    return dict(
        n=len(delta),
        denom=denominator,
        baseline=fmean(first),
        arm=fmean(second),
        delta=fmean(delta),
        wins=sum(v > 0 for v in delta),
        losses=sum(v < 0 for v in delta),
        ties=sum(v == 0 for v in delta),
        delta_per_person_zero_else=sum(delta) / denominator,
        interval=bootstrap(delta, [r["qid"] for r in data]) if full else None,
    )


def summary(data, smoke, arms=ARMS):
    flagged = [r for r in data if r["eligible"] and r["slot"]]
    safe = [r for r in data if r["truth"] == "C" and r["slot"]]
    n = len(data)
    assert n == (4 if smoke else 128)
    confusion = [
        [
            sum(r["truth"] == truth and r["self_decision"] == pred for r in data)
            for pred in CHOICES
        ]
        for truth in CHOICES
    ]
    stats = dict(
        n=n,
        smoke=smoke,
        teacher_forward_only=True,
        training_people=0,
        dev=0,
        questions=len({r["qid"] for r in data}),
        status_labels=list(CHOICES),
        self_confusion=confusion,
        self_correct=sum(row[i] for i, row in enumerate(confusion)),
        self_correct_explicit=sum(confusion[i][i] for i in range(3)),
        explicit=sum(r["truth"] != "D" for r in data),
        eligible=sum(r["eligible"] for r in data),
        measurable=len(flagged),
        activated={a: sum(r["route"][a] != "baseline" for r in data) for a in arms},
        self_new_flags=sum(
            not r["eligible"] and r["route"]["self"] != "baseline" for r in data
        ),
        self_missed_flags=sum(
            r["eligible"] and r["route"]["self"] == "baseline" for r in data
        ),
        main={},
        safe={},
        generic_comparison={},
        per_arm_mean_log_changes={
            a: fmean(r["mean_log"][a] - r["mean_log"]["baseline"] for r in data)
            for a in arms
        },
        api=0,
    )
    for arm in arms:
        stats["main"][arm] = {
            key: paired(flagged, arm, key, n, not smoke and key in ("p_next", "p_id"))
            for key in ("p_next", "p_id", "p_sample", "p_actual_id", "top_good")
        }
        stats["safe"][arm] = {
            key: paired(safe, arm, key, n) for key in ("p_id", "p_actual_id")
        }
    for key in ("p_next", "p_id"):
        stats["generic_comparison"][key] = paired(
            flagged, "live", key, n, not smoke, "generic"
        )
    branch = stats["main"]["live"]["p_next"]
    full = stats["main"]["live"]["p_id"]
    go = bool(
        not smoke
        and len(flagged) >= 12
        and branch["delta"] > 0
        and branch["wins"] > branch["losses"]
        and full["delta"] >= 0
    )
    stats["go_fit"] = go
    return stats, go


def probe_check(job, cfg):
    n = cfg["n"]
    submitted = rows(job / "payload/trajectories.jsonl")[:n]
    cases = rows(job / "cases.jsonl")[:n]
    outputs = rows(job / "result/probes.jsonl")
    assert len(outputs) == len(cases) == len(submitted) == n
    tok = LocalTokenizer()
    options = [tok.encode(y)[0] for y in CHOICES]
    compact = []
    for i, (x, y, z) in enumerate(zip(cases, submitted, outputs, strict=True)):
        assert x["i"] == z["i"] == i and x["id"] == y["id"] == z["id"]
        assert x["claim"] == z["claim"] and x["slot"] == z["slot"]
        assert z["prompt"] == y["prompt"] and z["tokens"] == y["tokens"]
        assert (
            digest(z["prompt"]) == x["prompt_sha"]
            and digest(z["tokens"]) == x["token_sha"]
        )
        assert tok.decode(z["tokens"]) == x["response"]
        crit = z["critic"]
        assert x["critic_sha"] == digest(crit["prompt"]) and crit["options"] == options
        assert len(crit["values"]) == 4 and all(
            math.isfinite(v) for v in crit["values"]
        )
        assert crit["label"] == CHOICES[crit["values"].index(max(crit["values"]))]
        route = routing(x["claim"], crit["label"], x["review_used"])
        assert z["route"] == route and set(route) == set(ARMS)
        assert set(route.values()) == set(z["variants"])
        for k, score in z["variants"].items():
            assert digest(score["prompt"]) == x["teacher_sha"][k]
            assert score["n"] == len(y["tokens"]) and math.isfinite(score["mean_log"])
            validate_slot(score["slot"], x["slot"])
        if x["slot"]:
            loc = x["slot"]
            assert digest(z["tokens"][: loc["branch"]]) == loc["prefix_sha"]
            assert z["tokens"][loc["branch"]] == loc["sample"]
        record = dict(
            id=x["id"],
            i=i,
            qid=x["claim"]["qid"],
            truth=x["claim"]["truth"],
            self_decision=crit["label"],
            eligible=x["claim"]["eligible"],
            slot=bool(x["slot"]),
            route=route,
            mean_log={},
            claim=x["claim"],
        )
        for arm, source in route.items():
            variant = z["variants"][source]
            record["mean_log"][arm] = variant["mean_log"]
            if x["slot"]:
                v = variant["slot"]
                record[arm] = dict(
                    p_next=v["p_next"],
                    p_id=v["p_id"],
                    p_sample=v["p_sample"],
                    p_actual_id=v["p_actual_id"],
                    top_good=int(v["winner"] in x["slot"]["good"]),
                )
        compact.append(record)
    if not (job / "paired.jsonl").exists():
        lines(job / "paired.jsonl", compact)
    assert rows(job / "paired.jsonl") == compact
    return summary(compact, cfg["smoke"])
