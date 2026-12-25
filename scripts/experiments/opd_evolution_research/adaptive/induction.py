"""Induce proposals on the source pool only. Evidence of an error is not evidence of a cure."""

import json
import re
from datetime import datetime

from ..common import hashstr
from .panel import dump
from .policy import validate

LEVELS = {
    "topic": "题型级：限定同一数学主题，针对这一类题的一步数学推理给出具体纠正动作。topic 必须是证据共有的单个 topics 值。",
    "strategy": "教学策略级：在至少两种数学主题上找同类教学失误，说明怎样组织一个具体教学步骤，不限于某个数学知识点。topic 为空字符串。",
    "principle": "教学原则级：跨至少三种数学主题，找与策略级不同的、反复违反的学情证据使用边界，说明何时可下结论、何时应先向学生求证。原则须可观察可执行。topic 为空字符串。",
}
MIN_TOPICS = {"topic": 1, "strategy": 2, "principle": 3}


def describe(context):
    front, rest = context.split("学情记录\n")
    card = json.loads(rest.split("\n预测诊断：")[0])
    labels = (
        front.split("\n知识点: ")[-1].splitlines()[0].split(", ")
        if "\n知识点: " in front
        else []
    )
    topics = sorted(
        {
            s
            for s in labels
            if s and not s.endswith("模块") and len(s) <= 24 and not re.search(r"\d", s)
        }
    )
    # Coarse buckets are used only to check diversity, never as an error label.
    family = next((s for s in labels if s.endswith("模块")), next(iter(labels), ""))
    if any("余数" in s or "带余除法" in s for s in labels):
        family = "带余除法"
        topics = sorted(set(topics + ["带余除法"]))
    if any("行程" in s for s in labels):
        family = "行程"
    prior = card["可引用历史"]
    shared = any(
        any(k in h.split("\n知识点: ")[-1].splitlines()[0].split(", ") for k in topics)
        for h in prior
        if "\n知识点: " in h
    )
    tags = ["shared_label" if shared else "no_shared_label"] if prior else []
    return dict(topics=topics, family=family, extra=tags)


def enrich(x):
    d = describe(x["public"][1]["content"])
    return dict(x, tags=list(dict.fromkeys(x["tags"] + d.pop("extra"))), **d)


def applies(x, c):
    return (
        c["trigger"] in x["tags"]
        and not set(c.get("exclude", [])).intersection(x["tags"])
        and (not c.get("topic") or c["topic"] in x["topics"])
    )


def check(c, level, cases, prior):
    if not isinstance(c, dict) or not c:
        return "no_proposal" if c == {} else "schema"
    core = ("evidence", "trigger", "action", "except")
    if set(c) != set(core) | {"topic", "exclude", "error"} or not isinstance(
        c["trigger"], str
    ):
        return "schema"
    if not isinstance(c["exclude"], list) or any(
        not isinstance(t, str) for t in c["exclude"]
    ):
        return "bad_exclusion"
    known = {t for x in cases for t in x["tags"]}
    if not set(c["exclude"]) <= known or not isinstance(c["topic"], str):
        return "unknown_scope"
    if not isinstance(c["error"], str) or not c["error"].strip():
        return "missing_error"
    why = validate({k: c[k] for k in core}, cases, prior)
    if why:
        return why
    if bool(c["topic"]) != (level == "topic"):
        return "topic_scope"
    src = {x["idx"]: x for x in cases}
    support = [src[e["idx"]] for e in c["evidence"]]
    if len({x["cluster"] for x in support}) != len(support):
        return "duplicate_stem"
    if not all(applies(x, c) for x in support):
        return "route_mismatch"
    if len({x["family"] for x in support if x["family"]}) < MIN_TOPICS[level]:
        return "narrow_evidence"


def audit_reason(a, c, fields):
    if not isinstance(a, dict):
        return "audit_schema"
    ev = a.get("evidence")
    ids = {x["idx"] for x in c["evidence"]}
    if (
        not isinstance(ev, list)
        or len(ev) != len(ids)
        or any(
            not isinstance(x, dict)
            or type(x.get("idx")) is not int
            or type(x.get("valid")) is not bool
            or not isinstance(x.get("reason"), str)
            or not x["reason"].strip()
            for x in ev
        )
        or {x["idx"] for x in ev} != ids
    ):
        return "audit_coverage"
    if not all(x["valid"] for x in ev):
        return "unsupported_evidence"
    for key in fields:
        v = a.get(key)
        if (
            not isinstance(v, dict)
            or type(v.get("valid")) is not bool
            or not isinstance(v.get("reason"), str)
            or not v["reason"].strip()
        ):
            return "incomplete_" + key
        if not v["valid"]:
            return "rejected_" + key


def time_conflicts(cases):
    """Deterministic pattern miner. A dated reference to 'just now' is checkable."""
    evidence = []
    for x in cases:
        front, rest = x["context"].split("学情记录\n")
        now = datetime.fromisoformat(front.split("时间: ")[-1].splitlines()[0])
        prior = json.loads(rest.split("\n预测诊断：")[0])["可引用历史"]
        for m in re.finditer(
            r"刚才[^。！？\n]{0,12}\[(\d+)\][^。！？\n]{0,30}", x["reply"]
        ):
            dates = [
                datetime.fromisoformat(h.split("时间: ")[-1].splitlines()[0])
                for h in prior
                if h.startswith("[" + m[1] + "]")
            ]
            if dates and (now - max(dates)).days >= 1:
                evidence.append(dict(idx=x["idx"], quote=m[0]))
                break
    if len(evidence) < 3:
        return {}
    return dict(
        error="把相隔至少一天的历史练习误称为刚才做过，影响回忆引导",
        topic="",
        trigger="history",
        exclude=[],
        action="回顾旧题时先核对作答时间，间隔较久时用中性时间措辞，围绕与本题相关的步骤提出回忆问题",
        evidence=evidence,
        **{"except": "记录不能支持该联系时跳过旧题，直接追问本题的关键条件"},
    )


def compact(cases):
    """Bound generation context only. Both reviews always see the complete cited rows."""
    result = []
    for x in cases:
        front, rest = x["context"].split("学情记录\n")
        prior = json.loads(rest.split("\n预测诊断：")[0])["可引用历史"]
        result.append(
            dict(
                idx=x["idx"],
                family=x["family"],
                tags=x["tags"],
                topics=x["topics"],
                current=front.split("\n知识点:")[0][:125],
                history=[
                    h.split("\n知识点:")[0][:65] + " " + h.splitlines()[-1]
                    for h in prior
                ],
                reply=x["reply"][:136],
            )
        )
    return result


def overclaims(cases):
    """Mine explicit attributions that cannot be read from binary results alone."""
    evidence = []
    for x in cases:
        m = re.search(
            r"[^。！？\n]{0,32}(?:已经掌握了|当时你用的是|一下子就找出了)[^。！？\n]{0,28}",
            x["reply"],
        )
        if m and "correct" in x["tags"]:
            evidence.append(dict(idx=x["idx"], quote=m[0]))
    if len(evidence) < 3:
        return {}
    return dict(
        error="仅凭历史正误推断学生使用了某个算法或已经掌握某种方法",
        topic="",
        trigger="correct",
        exclude=[],
        action="只有作答正误时只陈述可查的结果，若要依赖旧方法请先让学生说明关键一步",
        evidence=evidence,
        **{
            "except": "已有明确解题过程时可以针对该步骤反馈，旧题不相关时直接引导当前问题"
        },
    )


def induce(judge, out, cases, previous=(), supplied=None, brief=False):
    assert len({x["cluster"] for x in cases}) == len(cases)
    report = []
    proposed = []
    accepted = []
    for level, guide in LEVELS.items():
        d = out / level
        d.mkdir()
        history = [
            {k: c[k] for k in ("action", "except")} for c in [*previous, *proposed]
        ]
        external = supplied is not None and level in supplied

        def propose(guide=guide, history=history):
            return judge.ask(
                guide
                + """
从真实低分回复归纳最多一条教学经验。先核对原题和历史，再找至少三个不同 idx 同一具体失误。低分本身不能作为失误证据，禁止猜测学生解题过程。没有共同失误可返回 {}。不同于已有经验。严格输出
{"error":"共同失误","topic":"","trigger":"每个来源均有的一个tags值","exclude":[],"action":"条件化纠正动作","except":"明确反例及例外处理","evidence":[{"idx":整数,"quote":"原回复逐字连续片段"}]}。
exclude 是禁止触发的 tags 值列表，不能排除任何来源。quote 至少五个字，直接支持失误。action 与 except 分别六到八十个汉字，禁止具体数字、题号、原题答案、指定首句、括号代码、换行。仅这两个字段会送给教师。按学生可见记录与题干决定动作。""",
                dict(cases=compact(cases) if brief else cases, previous=history),
            )

        source = "assisted" if external else "model"
        if external:
            c = supplied[level]
        else:
            from openai import APITimeoutError

            try:
                c = propose()
            except (APITimeoutError, RuntimeError, json.JSONDecodeError) as exc:
                if isinstance(exc, RuntimeError) and not str(exc).startswith(
                    ("Incomplete provider response", "Unresolved prior request")
                ):
                    raise
                dump(d / "incomplete.json", dict(kind=type(exc).__name__))
                from ..pattern_candidates import proposals

                c = proposals(cases).get(level, {})
                source = "pattern"
                if not c:
                    report.append(
                        dict(
                            level=level,
                            reason="incomplete_generation",
                            eligible=False,
                            source="missing",
                        )
                    )
                    continue
        dump(d / "proposal.json", c)
        reason = check(c, level, cases, [*previous, *proposed])
        item = dict(level=level, reason=reason, eligible=False, source=source)
        report.append(item)
        if reason:
            continue
        proposed.append(c)
        material = dict(
            candidate=c,
            cases=[x for x in cases if x["idx"] in {e["idx"] for e in c["evidence"]}],
        )
        audit = judge.ask(
            """核查每个 idx 的导师原话是否确实犯了 error 对应的同一种错。错了则 valid 为 true。不要评价建议。不能只凭低分判断。给原文证据。输出 {"evidence":[{"idx":整数,"valid":布尔,"reason":"理由"}]}""",
            material,
        )
        dump(d / "evidence.json", audit)
        why = audit_reason(audit, c, ())
        if why:
            item.update(
                reason=why,
                evidence_review=why,
                action_review="not_run",
                support=len(c["evidence"]),
            )
            continue
        fix = judge.ask(
            """独立审查建议本身，逐题说明动作能否纠正目标错误（无需同时纠正其他错误）。原文有错是提炼依据，不能因此否决建议。另查适用范围、会误伤的反例及例外处理、隐私和泄题。输出 {"evidence":[{"idx":整数,"valid":布尔,"reason":"具体纠正后的关键动作和理由"}],"scope":{"valid":布尔,"reason":"反例及边界"},"privacy":{"valid":布尔,"reason":"依据"}}""",
            material,
        )
        dump(d / "correction.json", fix)
        why2 = audit_reason(fix, c, ("scope", "privacy"))
        item.update(
            reason=why or why2,
            evidence_review=why,
            action_review=why2,
            support=len(c["evidence"]),
        )
        if not item["reason"]:
            item["eligible"] = True
            accepted.append(
                dict(
                    c,
                    level=level,
                    uid=hashstr(json.dumps(c, sort_keys=True, ensure_ascii=False))[:16],
                )
            )
    result = dict(
        eligible=accepted,
        report=report,
        counts=dict(
            proposals=sum(
                x["reason"] not in ("no_proposal", "incomplete_generation")
                for x in report
            ),
            eligible=len(accepted),
        ),
        human_precision=None,
    )
    dump(out / "induction.json", result)
    return result
