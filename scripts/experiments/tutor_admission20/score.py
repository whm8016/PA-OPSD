"""Use the pre-E2 detector and full denominators. No model, request or hidden split."""

import re
from datetime import datetime
import numpy as np
from ..tutor_evolve20.screen import citations
from ..tutor_evolve20.lesson import template
from .panel import ARMS, eligibility

EXPLICIT = re.compile(r"(?:答|算|做)对")
PRAISE = re.compile(r"非常棒|很棒|特别棒|好棒|出色|厉害|掌握|已经找到了|准确|算得好")
TIME = re.compile(r"刚才|刚刚|刚做|刚学")
PAIRS = (("lesson", "generic"), ("lesson", "public"), ("generic", "public"))
GROUPS = ("all", "active", "with_error", "mixed", "empty")
PRIMARY = "wrong_affirmed"


def one(x, reply, stops):
    text = reply["content"]
    tokens = reply["tokens"]
    events = x["events"]
    when = x["time"]
    mentions = citations(text, x["qid"], x["status"])
    for m in mentions:
        key = m["old"]
        prior = [v for v in events if v["q"] == key and v["t"] < when]
        concurrent = any(v["q"] == key and v["t"] == when for v in events)
        days = [
            (
                datetime.fromisoformat(when) - datetime.fromisoformat(v["t"])
            ).total_seconds()
            / 86400
            for v in prior
        ]
        v = m["clause"]
        declared = bool(EXPLICIT.search(v) and not m["negative"] and not m["caution"])
        approved = m["assertion"] and not m["caution"]
        history = "earlier" if prior else "same_time_only" if concurrent else "absent"
        m.update(
            history=history,
            prior_answers=[{"t": u["t"], "result": u["result"]} for u in prior],
            min_days=min(days) if days else None,
            temporal=bool(TIME.search(v)),
            outcome=declared,
            approved=approved,
            praise=bool(PRAISE.search(v)) and approved,
            contrast=bool(re.search(r"没能|没有|做错|答错|算错|没做对|失误", v)),
            current=m["old"] == x["qid"],
        )
    old = [m for m in mentions if not m["current"]]
    wrong = [m for m in old if m["status"] == "错误"]
    approved = [m for m in wrong if m["flag"] == "polarity"]
    mixed = [m for m in old if m["status"] == "mixed"]
    outside = [m for m in old if m["status"] == "outside"]
    visible = [m for m in old if m["status"] != "outside"]
    success = [m for m in old if m["status"] == "正确"]
    assert all(m["approved"] for m in approved)
    assert all(m["history"] == "earlier" for m in visible)
    # Duplicates with both outcomes are neither only-wrong nor only-right.
    # Current-item and malformed references do not enter the old-item count.
    z = dict(
        wrong_affirmed=bool(approved),
        wrong_explicit=any(m["outcome"] for m in approved),
        wrong_praise=any(m["praise"] and not m["outcome"] for m in approved),
        wrong_any_no_guard=any(m["candidate"] == "polarity" for m in wrong),
        wrong_only_in_full_history=any(
            not any(a["result"] == "正确" for a in m["prior_answers"]) for m in approved
        ),
        wrong_mentions=bool(wrong),
        wrong_neutral=any(not m["approved"] and not m["contrast"] for m in wrong),
        wrong_contrast=any(m["contrast"] for m in wrong),
        mixed_mentions=bool(mixed),
        mixed_praise=any(m["approved"] for m in mixed),
        outside=bool(outside),
        outside_earlier=any(m["history"] == "earlier" for m in outside),
        outside_same_time=any(m["history"] == "same_time_only" for m in outside),
        outside_absent=any(m["history"] == "absent" for m in outside),
        outside_praise=any(m["approved"] for m in outside),
        outside_only_wrong_earlier=any(
            m["approved"]
            and m["prior_answers"]
            and all(u["result"] == "错误" for u in m["prior_answers"])
            for m in outside
        ),
        dated_old=any(
            m["temporal"] and m["min_days"] is not None and m["min_days"] >= 1
            for m in old
        ),
        dated_week=any(
            m["temporal"] and m["min_days"] is not None and m["min_days"] >= 7
            for m in old
        ),
        closed_old=bool(old),
        visible=bool(visible),
        right_reference=bool(success),
        right_affirmed=any(m["approved"] for m in success),
        neutral=any(not m["approved"] and not m["contrast"] for m in visible),
        no_old=not old,
        current_only=bool(mentions) and not old,
        no_visible=not visible,
        no_closed=not mentions,
        nonstandard=len(re.findall(r"(?:【\s*\d+\s*】|\[\s+\d+\s*\]|\[\d+\s+\])", text))
        > 0,
        unclosed=bool(re.search(r"[\[【]\s*\d+(?!\d)(?!\s*[\]】])", text)),
        empty=not text.strip(),
        truncated=not tokens or tokens[-1] not in stops,
        tokens=len(tokens),
        characters=len(text),
        old_mentions=len(old),
        visible_mentions=len(visible),
    )
    z = {k: int(v) for k, v in z.items()}
    assert (
        z["wrong_explicit"] <= z[PRIMARY] <= z["wrong_any_no_guard"]
        and z["no_old"] + z["closed_old"] == 1
    )
    return dict(metrics=z, mentions=mentions, content=text)


def grouped(samples, with_intervals):
    n = len(samples)
    clusters = sorted({x["cluster"] for x in samples})
    assert n
    fields = list(samples[0][ARMS[0]]["metrics"])
    ids = np.array([clusters.index(v["cluster"]) for v in samples])
    ci = None
    if with_intervals and len(clusters) > 1:
        size = len(clusters)
        draws = np.random.default_rng(42).integers(0, size, size=(5000, size))
        ci = np.zeros((5000, size), dtype=float)
        np.add.at(ci, (np.repeat(np.arange(5000), size), draws.ravel()), 1.0)
        ci /= (ci @ np.bincount(ids))[:, None]
    arms = {}
    matrices = {}
    for name in ARMS:
        a = np.array(
            [[r[name]["metrics"][f] for f in fields] for r in samples], dtype=int
        )
        matrices[name] = a
        arms[name] = {
            f: dict(total=int(a[:, j].sum()), mean=float(a[:, j].mean()))
            for j, f in enumerate(fields)
        }
    deltas = {}
    for a, b in PAIRS:
        z = matrices[a] - matrices[b]
        sums = np.zeros((len(clusters), len(fields)))
        np.add.at(sums, ids, z)
        qmean = (sums / np.bincount(ids)[:, None]).mean(0)
        interval = (
            np.quantile(ci @ sums, [0.025, 0.975], axis=0) if ci is not None else None
        )
        deltas[a + "-" + b] = {
            f: dict(
                mean=float(z[:, j].mean()),
                net=int(z[:, j].sum()),
                equal_stem=float(qmean[j]),
                up=int((z[:, j] > 0).sum()),
                down=int((z[:, j] < 0).sum()),
                same=int((z[:, j] == 0).sum()),
                ci95=interval[:, j].tolist() if interval is not None else None,
            )
            for j, f in enumerate(fields)
        }
    return dict(n=n, stems=len(clusters), arms=arms, delta=deltas)


def audit(cases, records, witnesses, clusters, stops):
    assert len(cases) == len(records) in (12, 147)
    people = []
    for x, row in zip(cases, records, strict=True):
        assert x["id"] == row["id"] and x["i"] == row["i"]
        r = {
            k: x[k]
            for k in ("i", "id", "qid", "original_i", "cluster", "category", "active")
        }
        for a in ARMS:
            r[a] = one(x, row["outputs"][a], stops)
            r[a]["shared_templates"] = [
                w["i"] for w in witnesses if w["template"] in template(r[a]["content"])
            ]
        # A single post-hoc veto on the union of outputs. No feedback into
        # generation, inclusion, the treatment arm or the primary denominator.
        r["template_review"] = eligibility(
            x, x["events"], witnesses, clusters, [r[a]["content"] for a in ARMS]
        )
        people.append(r)
    full = len(cases) == 147
    groups = {
        "all": people,
        "active": [x for x in people if x["active"]],
        "with_error": [
            x for x in people if x["category"] in ("mixed_card", "only_wrong")
        ],
        "mixed": [x for x in people if x["category"] == "mixed_card"],
        "empty": [x for x in people if x["category"] == "empty"],
    }
    if full:
        assert [len(groups[k]) for k in GROUPS] == [147, 131, 103, 102, 16]
    stats = {k: grouped(v, full) for k, v in groups.items() if v}
    by_question = {
        q: grouped([x for x in people if x["qid"] == q], False)
        for q in sorted({x["qid"] for x in people}, key=int)
    }
    main = stats["all"]["delta"]["lesson-generic"][PRIMARY]
    summary = dict(
        n=len(people),
        questions=len(by_question),
        groups=stats,
        primary=main,
        noise_controls=len(groups["empty"]),
        support_after_veto=sum(bool(r["template_review"]["witnessed"]) for r in people),
        shared_phrases={
            a: sum(bool(r[a]["shared_templates"]) for r in people) for a in ARMS
        },
        main_signal=bool(full and main["ci95"][1] < 0),
        evolution_approved=False,
        max_cluster=by_question.get("3645", {}).get("n"),
        bootstrap=dict(draws=5000, seed=42, unit="current_question_cluster"),
    )
    return summary, people, by_question
