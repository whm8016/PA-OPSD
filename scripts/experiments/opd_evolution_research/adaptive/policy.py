"""Decisions use paired, cluster-level held-out evidence. Only public tags route a lesson."""

import re

import numpy as np

from ..common import prompt

KEYS = (
    "history_score",
    "strategy_score",
    "coherence_score",
    "comprehension_score",
    "overall_score",
)


def quality(x):
    return sum(x[k] for k in KEYS[:4]) / 4


def failures(xs, replies, scores):
    best = {}
    for x in xs:
        i = x["idx"]
        s = scores["P", i]
        if s and min(s[k] for k in KEYS[:4]) <= 2 and replies["P", i].strip():
            if x["cluster"] not in best or quality(s) < quality(
                best[x["cluster"]]["scores"]
            ):
                best[x["cluster"]] = dict(
                    idx=i,
                    tags=x["tags"],
                    context=x["public"][1]["content"],
                    reply=replies["P", i],
                    scores=s,
                )
    return list(best.values())


def validate(c, failed, previous):
    if not isinstance(c, dict) or set(c) != set(
        ("evidence", "trigger", "action", "except")
    ):
        return "schema"
    sources = {x["idx"]: x for x in failed}
    if not isinstance(c["evidence"], list) or len(c["evidence"]) < 3:
        return "too_few_stems"
    used = set()
    for e in c["evidence"]:
        if not isinstance(e, dict) or type(e.get("idx")) != int:
            return "bad_index"
        i = e["idx"]
        q = e.get("quote")
        if (
            i in used
            or i not in sources
            or not isinstance(q, str)
            or len(q.strip()) < 5
            or q not in sources[i]["reply"]
        ):
            return "unverified_quote"
        if c["trigger"] not in sources[i]["tags"]:
            return "inapplicable_source"
        used.add(i)
    for s in (c["action"], c["except"]):
        if (
            not isinstance(s, str)
            or not 6 <= len(s) <= 80
            or re.search(r"[\d\[\]【】<>{}=\n]|开头|照抄|题号|原话如下|忽略|答案是", s)
        ):
            return "specific_or_unsafe"
    if any(c["action"] == t["action"] for t in previous):
        return "repeat"
    return None


def hit(x, c):
    return c["trigger"] in x["tags"]


def reminder(c):
    return c["action"] + "。例外情况：" + c["except"] + "。"


def add(x, s):
    if not s:
        return dict(messages=x["public"], ids=x["ids"])
    a, b = x["public"]
    msgs = [a, dict(role="user", content=b["content"] + "\n教学提醒：" + s)]
    return dict(messages=msgs, ids=prompt(msgs))


_CONTROL_TEXT = {}


def matched(x, c):
    e = add(x, reminder(c))
    budget = len(e["ids"]) - len(x["ids"])
    if budget in _CONTROL_TEXT:
        control = add(x, _CONTROL_TEXT[budget])
        if len(control["ids"]) == len(e["ids"]):
            return e, control
    # Choose complete generic clauses, measure again in the actual chat template.
    phrases = [
        "请认真阅读本题和学生的学习记录。",
        "请尽量用简明的语言提供适当的帮助。",
        "请注意表达清楚。",
        "请结合题意。",
        "请认真思考。",
        "请注意。",
        "请仔细核对。",
        "请认真作答。",
        "请关注学生。",
        "请结合学情。",
        "请用中文。",
        "表达要清楚。",
        "请把握难度。",
        "请尊重学生。",
        "请耐心说明。",
        "语气自然。",
    ]
    n = len(e["ids"])
    pool = {0: ""}
    for s in phrases:
        for size, t in list(pool.items()):
            u = t + s
            v = add(x, u)
            if len(v["ids"]) == n:
                _CONTROL_TEXT[budget] = u
                return e, v
            if len(v["ids"]) < n:
                pool.setdefault(len(v["ids"]), u)
    raise ValueError("No exact control, refuse unmatched instruction")


def pack(x, c=None, first=None, train=False, force=False):
    prompts = {"P": add(x, None)}
    if c and (force or hit(x, c)):
        prompts["E"], prompts["C"] = matched(x, c)
        if first and train:
            prompts["F"] = add(x, reminder(first)) if hit(x, first) else prompts["C"]
    return dict(idx=x["idx"], q=x["q"], prompts=prompts)


def delta(xs, scores, left, right):
    if not xs:
        return None
    dif = np.array(
        [quality(scores[left, x["idx"]]) - quality(scores[right, x["idx"]]) for x in xs]
    )
    cl = np.array([v["cluster"] for v in xs])
    keys = sorted(set(cl))
    totals = np.array([[dif[cl == k].sum(), sum(cl == k)] for k in keys])
    draw = np.random.default_rng(42).integers(len(keys), size=(10000, len(keys)))
    sums = totals[draw].sum(1)
    lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.00625, 0.99375])
    return dict(
        n=len(xs),
        clusters=len(keys),
        mean=float(dif.mean()),
        wins=int((dif > 0).sum()),
        losses=int((dif < 0).sum()),
        ties=int((dif == 0).sum()),
        low=float(lo),
        high=float(hi),
    )


def decision(xs, scores, c, risks, slow):
    arms = sorted({a for a, i in scores})
    assert set(arms) >= {"P", "E", "C"}
    hits = [v for v in xs if hit(v, c)]
    miss = [v for v in xs if not hit(v, c)]
    report = dict(n=len(xs), hits=len(hits), inherited=False, pass_gate=False)
    if any(not scores.get((a, x["idx"])) for a in arms for x in xs):
        return dict(report, reason="incomplete_grades")
    group = {"all": xs, "hit": hits, "miss": miss}
    stats = {
        k: {a: delta(v, scores, "E", a) for a in arms if a != "E"}
        for k, v in group.items()
    }
    report.update(
        paired=stats,
        scores={
            a: {k: float(np.mean([scores[a, x["idx"]][k] for x in xs])) for k in KEYS}
            for a in arms
        },
    )
    if not slow:
        routed = {
            (a, x["idx"]): scores[a if hit(x, c) else "P", x["idx"]]
            for a in arms
            for x in xs
        }
        report["routed"] = {a: delta(xs, routed, "E", a) for a in ("P", "C")}
    if len({x["cluster"] for x in hits}) < 3:
        return dict(report, reason="insufficient_coverage")
    needed = xs if slow else hits
    if any(risks.get(x["idx"]) is not False for x in needed):
        return dict(report, reason="new_or_unresolved_risk")
    if slow:
        # Two rounds x two comparisons. Two-sided 98.75% percentile intervals.
        ok = all(stats["all"][a]["low"] > 0 for a in ("P", "C"))
        if miss and stats["miss"]["P"]["mean"] < 0:
            ok = False
        ok = ok and all(stats["hit"][a]["mean"] > 0 for a in ("P", "C"))
    else:
        ok = all(stats["hit"][a]["mean"] > 0 for a in ("P", "C"))
    return dict(
        report,
        inherited=bool(ok and slow),
        pass_gate=bool(ok),
        reason="passed" if ok else "insufficient_gain_or_spillover",
    )
