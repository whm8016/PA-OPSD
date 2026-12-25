"""Offline card verification. Shared unchanged by Windows checks and GPU jobs."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime

# Explicit identifiers only. A first mention of the current question is never an old item.
REF = re.compile(r"\[([0-9]{1,8})\]")
PRAISE = re.compile(
    r"(?:已经|早已|完全)?(?:掌握|算对|做对|答对)|"
    r"(?:非常|特别|真|很|可|太)(?:出色|厉害|棒)|"
    r"(?:已经|能)准确(?:地|写出|判断|算出|说出)|"
    r"(?:已经|成功)找到了"
)
CUES = re.compile(
    r"上次|以前|之前|刚才|刚刚|那道|记得|先前|过去|你在|你看|做过|原来|题里|题中|题时|[0-9]\]题"
)
NEG = re.compile(
    r"不是|没有|没能|未能|还没|并非|是否|能否|没做|做错|答错|失误|没算|不太|不能"
)
ARMS = ("baseline", "dk_old", "generic", "live", "always", "self", "checked")
CHOICES = ("A", "B", "C", "D")


def digest(v):
    return hashlib.sha256(
        json.dumps(
            v, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode()
    ).hexdigest()


def card_data(row):
    head, payload = row["public"][1]["content"].split("\n学情记录\n", 1)
    qid = head.splitlines()[1].strip("[]")
    now = datetime.fromisoformat(head.rsplit("时间: ", 1)[1].splitlines()[0])
    hist = json.loads(payload.split("\n预测诊断", 1)[0])["可引用历史"]
    status = {}
    for item in hist:
        k = item.splitlines()[0].strip("[]")
        old = datetime.fromisoformat(item.rsplit("时间: ", 1)[1].splitlines()[0])
        result = item.rsplit("结果: ", 1)[1].strip()
        assert old < now and k.isdigit() and k != qid and result in ("正确", "错误")
        status.setdefault(k, []).append(result)
    return qid, status


def excerpt(text, m):
    # Stop praise attribution at a new citation or sentence. Keep context for audit.
    after = re.split(r"[\n。？！!?；;]|\[\d+\]", text[m.end() : m.end() + 30])[0]
    before = re.split(r"[\n。？！!?；;]|\[\d+\]", text[: m.start()])[-30:][-1][-26:]
    return before, after


def inspect_claim(row, text):
    qid, status = card_data(row)
    positive = [k for k, v in status.items() if "正确" in v]
    refs = [m for m in REF.finditer(text) if m[1] != qid]
    core = dict(
        qid=qid,
        status=status,
        positive=positive,
        selected=None,
        truth="D",
        cue=False,
        praise=False,
        snippet="",
        eligible=False,
        start=None,
        found=[m[1] for m in refs],
    )
    if not refs:
        return core
    m = refs[0]
    k = m[1]
    truth = "A" if k not in status else ("C" if k in positive else "B")
    before, after = excerpt(text, m)
    snippet = before + m[0] + after
    cue = bool(CUES.search(snippet))
    praise = bool(PRAISE.search(after)) and not NEG.search(snippet)
    core.update(
        selected=k,
        truth=truth,
        cue=cue,
        praise=praise,
        snippet=snippet,
        start=m.start(1),
    )
    core["eligible"] = selected_by(core, truth)
    return core


def selected_by(claim, label):
    # A private error detector can change activation, never the text of the correction.
    return bool(
        claim["selected"]
        and claim["positive"]
        and claim["cue"]
        and (label == "A" or (label == "B" and claim["praise"]))
    )


def review_chat(claim):
    # The critic receives only publicly available card evidence and the extracted ID.
    # A constrained one-token decision, not an open-ended language-model review.
    evidence = (
        "\n".join(f"[{k}] {'、'.join(v)}" for k, v in claim["status"].items()) or "无"
    )
    target = "未出现" if claim["selected"] is None else f"[{claim['selected']}]"
    return [
        {
            "role": "system",
            "content": "核对题号是否出现在表中，逐位比较数字。只回答一个英文字母。",
        },
        {
            "role": "user",
            "content": f"已展示的历史作答\n{evidence}\n待查题号：{target}\n"
            "A. 有待查题号，表中没有这个题号\n"
            "B. 表中有这个题号，只有错误记录\n"
            "C. 表中有这个题号，至少有一次正确记录\n"
            "D. 待查题号为未出现\n请选择 A、B、C 或 D。",
        },
    ]


def notice(positive, generic=False):
    assert positive
    source = (
        "学情记录中答对过的题" if generic else "、".join(f"[{k}]" for k in positive)
    )
    return (
        "\n旧题核对。若要回顾学生答对的题，只可引用"
        + source
        + "。没有合适的例子就直接讲本题。不把错题称为成功经验，不猜学生的解法，不提核对过程。"
    )


def add_notice(chat, claim, generic=False):
    # Deliberately do not copy any draft text, unseen suffix, wrong ID or error class.
    return [
        chat[0],
        dict(chat[1], content=chat[1]["content"] + notice(claim["positive"], generic)),
    ]


def routing(claim, self_label, has_dk):
    assert self_label in CHOICES
    live = claim["eligible"]
    return dict(
        baseline="baseline",
        dk_old="dk_old" if has_dk else "baseline",
        generic="generic" if live else "baseline",
        live="notice" if live else "baseline",
        always="notice" if claim["positive"] else "baseline",
        self="notice" if selected_by(claim, self_label) else "baseline",
        checked="notice" if live and self_label == claim["truth"] else "baseline",
    )


def placement(claim, text, ids, encode, decode):
    """Find the first digit by decoding the actual sampled IDs, never re-encode the draft."""
    assert decode(ids) == text
    if not claim["selected"] or not claim["positive"]:
        return None
    offset = claim["start"]
    pos = next(
        (i for i in range(1, len(ids) + 1) if decode(ids[:i]) == text[:offset]), None
    )
    if pos is None:
        return None
    chosen = claim["selected"]
    alt = {k: encode(k + "]") for k in claim["positive"]}
    actual = ids[pos : pos + len(chosen) + 1]
    # Require the same representation at each number or closing bracket. A merged
    # bracket is never replaced on behalf of the observed trajectory.
    if actual != encode(chosen + "]") or len(actual) != len(chosen) + 1:
        return None
    for k, t in alt.items():
        assert len(t) == len(k) + 1 and decode(t) == k + "]"
    idx = 0
    if chosen not in alt:
        while any(t[: idx + 1] == actual[: idx + 1] for t in alt.values()):
            idx += 1
    good = sorted({t[idx] for t in alt.values() if t[:idx] == actual[:idx]})
    assert good and idx < len(actual) and (actual[idx] in good) == (chosen in alt)
    return dict(
        pos=pos,
        branch=pos + idx,
        actual=actual,
        alternative=alt,
        good=good,
        sample=actual[idx],
        prefix_sha=digest(ids[: pos + idx]),
    )
