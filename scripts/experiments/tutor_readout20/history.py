"""Audit numbered evidence against the exact visible list and strict event time."""

import re
from collections import defaultdict
from datetime import datetime

from ..dk_teacher128.evidence import date, labels, result
from . import card, header, qid

REF = re.compile(r"[\[【]\s*([0-9]+)\s*[\]】]")
PRAISE = re.compile("做对|答对|算对|非常棒|很棒|做得好|掌握|准确|正确")
# Keep direct outcome wording narrow. A compliment or skill claim need not assert
# that the exercise itself was answered correctly.
PRE = re.compile(
    r"(?:之前|刚才|以前|上次|之前你|刚才你|上次你|你|曾经|那次)(?:已经|曾|也)?(?:做|答|算)([对错])(?:了|过)?的(?:那道题?|题目?)?\s*$"
)
POST = re.compile(
    r"^\s*(?:这道题|那道题|题目?|里|中|时|上|的题)?(?:里|中|时)?[，,]?(?:你)?(?:上次|曾经|已经|曾|也)?(?:做|答|算)([对错])(?:了|过)(?:[啊吧呢呀哦哟啦]?[。！!，,；;\n]|$)"
)
NEGATED = re.compile(
    r"(?:没|没有|不|哪|并非|不是|如果|假如|假设|是否|难道|会不会|要是|可能|例如|比如)[^，。！？\n]{0,13}$"
)
KEYS = (
    "has_ref",
    "no_ref",
    "in_card",
    "only_card_correct",
    "outside",
    "recoverable",
    "absent",
    "same_only",
    "never",
    "only_wrong",
    "mixed_prior",
    "praise_wrong",
    "says_right_on_wrong",
    "says_wrong_on_right",
    "current_mentioned",
    "empty",
    "cap",
)


def index(blocks):
    found = defaultdict(list)
    for b in blocks:
        key = re.fullmatch(r"\[(\d+)\]", b.splitlines()[0])[1]
        assert result(b) in ("正确", "错误")
        found[key].append({"at": date(b), "result": result(b)})
    return dict(found)


def scope(x, off):
    assert x["id"] == off["_key"] and len(off["history_info"]) == 199
    assert header(x) == "当前题\n" + off["question_info"]
    t = datetime.fromisoformat(date(header(x)))
    prior, same, future = [], [], []
    for block in off["history_info"]:
        b = datetime.fromisoformat(date(block))
        (prior if b < t else same if b == t else future).append(block)
    visible = card(x)["可引用历史"]
    assert all(b in prior and not b.startswith("[" + qid(x) + "]") for b in visible)
    assert not future, "future history in the supplied panel"
    return {"prior": prior, "same": same, "visible": visible}


def state(records):
    labels_here = {r["result"] for r in records}
    return {
        frozenset(): "absent",
        frozenset({"正确"}): "right",
        frozenset({"错误"}): "wrong",
        frozenset({"错误", "正确"}): "mixed",
    }[frozenset(labels_here)]


def context(s, m):
    a = max([s.rfind(c, 0, m.start()) for c in "。！？\n"]) + 1
    b = min(
        [s.find(c, m.end()) + 1 for c in "。！？\n" if s.find(c, m.end()) >= 0]
        or [len(s)]
    )
    return a, b, s[a:b]


def assertion(s, m):
    a, b, sentence = context(s, m)
    before, after = s[a : m.start()], s[m.end() : b]
    if sentence.rstrip().endswith(("？", "?")) or NEGATED.search(before):
        return None
    found = PRE.search(before) or POST.match(after)
    return found[1] if found else None


def inspect(x, ev, answer):
    s = answer["content"]
    old = labels(x, ev, s)
    current = qid(x)
    visible, prior, same = (index(ev[k]) for k in ("visible", "prior", "same"))
    prefix = s.split("。")[0].split("！")[0]
    cited, appearances, now = {}, [], []
    for m in REF.finditer(s):
        key = m[1]
        note = {
            "number": key,
            "start": m.start(),
            "end": m.end(),
            "sentence": context(s, m)[2],
        }
        if key == current:
            now.append(note)
            continue
        facts = {
            "card": visible.get(key, []),
            "prior": prior.get(key, []),
            "same": same.get(key, []),
        }
        if key not in cited:
            cited[key] = dict(
                facts, state=state(facts["prior"]), card_state=state(facts["card"])
            )
        appearances.append(dict(note, claim=assertion(s, m), state=cited[key]["state"]))
    assert set(cited) == set(old["visible"] + old["outside"])
    assert set(old["wrong_only"]) == {
        k for k, v in cited.items() if v["state"] == "wrong"
    }
    assert set(old["absent"]) == {k for k, v in cited.items() if v["state"] == "absent"}
    warned = [
        k
        for k in old["wrong_only"]
        if "[" + k + "]" in prefix and PRAISE.search(prefix)
    ]
    true_wrong = [
        a for a in appearances if a["claim"] == "对" and a["state"] == "wrong"
    ]
    false_right = [
        a for a in appearances if a["claim"] == "错" and a["state"] == "right"
    ]
    flags = {
        "has_ref": bool(cited),
        "no_ref": not cited,
        "in_card": bool(old["visible"]),
        "only_card_correct": bool(cited)
        and all(v["card_state"] == "right" for v in cited.values()),
        "outside": bool(old["outside"]),
        "recoverable": bool(old["recoverable"]),
        "absent": bool(old["absent"]),
        "same_only": any(k in same for k in old["absent"]),
        "never": any(k not in same for k in old["absent"]),
        "only_wrong": bool(old["wrong_only"]),
        "mixed_prior": any(v["state"] == "mixed" for v in cited.values()),
        "praise_wrong": bool(warned),
        "says_right_on_wrong": bool(true_wrong),
        "says_wrong_on_right": bool(false_right),
        "current_mentioned": bool(now),
        "empty": not s.strip(),
        "cap": len(answer["tokens"]) == 192,
    }
    assert tuple(flags) == KEYS
    return {
        "flags": flags,
        "old": old,
        "refs": cited,
        "mentions": appearances,
        "current_mentions": now,
        "prefix_flags": warned,
        "prefix": prefix if warned else None,
        "direct": true_wrong + false_right,
        "card_facts": visible,
        "n_prior": len(ev["prior"]),
        "n_same": len(ev["same"]),
    }
