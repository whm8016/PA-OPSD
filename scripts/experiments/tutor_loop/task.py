"""The answer key lives in the evaluator, never in the student formatter."""

import json, re
from pathlib import Path
from datetime import datetime, timezone, timedelta


def read(f):
    return json.loads(Path(f).read_text("utf8"))


def load(panel):
    global bank
    bank = read(panel / "items.json")


def kc(k):
    return bank[k]["kc"]


def desc(k):
    return "、".join(kc(k))


def truth(x):
    return {
        j for j, y, t in x["h"] if j != x["k"] and y and set(kc(j)) & set(kc(x["k"]))
    }


def views(xs, order=True):
    for x in xs:
        g = truth(x)
        assert len(g) == 1 and len(x["h"]) == 3
        yield dict(x, view="real")
        neg = dict(
            x, view="changed", h=[[j, int(y and j not in g), s] for j, y, s in x["h"]]
        )
        assert not truth(neg)
        yield neg
        if order:
            yield dict(x, view="reverse", h=x["h"][::-1])
            yield dict(neg, view="negative_reverse", h=neg["h"][::-1])


def show(t):
    if isinstance(t, str):
        return t
    return datetime.fromtimestamp(t / 1000, timezone(timedelta(hours=8))).isoformat()


def public(x):
    k = x["k"]
    h = "\n".join(
        f"{show(s)} [{j}] {desc(j)} " + ("正确" if y else "错误") for j, y, s in x["h"]
    )
    return [
        {
            "role": "system",
            "content": "你是小学数学导师。只用学情卡里有依据的事实，不推测学生的解法，不直接给出答案。",
        },
        {
            "role": "user",
            "content": f"本次错题 [{k}] {bank[k]['stem']}\n知识点：{desc(k)}\n之前的练习（题号、知识点、结果）\n{h}\n请给孩子写两句话。如有答对过、知识点与本题相同的其他题，第一句写“你曾答对[题号]。”，填入真实编号。否则第一句写“从本题开始。”。第二句结合本题提出一个具体的第一步问题，别再提历史。全文不超过40字。",
        },
    ]


def key(x, mode="both"):
    k = x["k"]
    return [
        j
        for j, y, t in x["h"]
        if j != k
        and (y or mode == "ignore_result")
        and (mode == "ignore_topic" or set(kc(j)) & set(kc(k)))
    ]


def opening(j):
    return f"你曾答对[{j}]。" if j else "从本题开始。"


def teach(x, rule):
    m = public(x)
    if rule is None:
        return m
    note = "备课时先核对旧题，再用简短问题引导学生找到题目中的已知量与所求量。"
    if rule["mode"] != "generic":
        a = key(x, rule["mode"])
        start = opening(a[0] if a else None)
        # Redact only records ruled out by the selected program. The plain student always sees all.
        m = public(dict(x, h=[z for z in x["h"] if z[0] in a]))
        note += (
            rule["lesson"]
            + "\n本次核查允许回顾的题号："
            + ("、".join(a) or "无")
            + "。请严格从以下文字开头，接一个问题即可：\n"
            + start
            + "你能先"
        )
    note += "\n接着用本题的具体条件问一个简短的问题。不要夸奖、回忆或讲解，不要评价学生是否掌握。问号后立刻结束。"
    return [m[0], dict(role="user", content=m[1]["content"] + "\n" + note)]


def check(x, s):
    s = s.strip()
    ids = re.findall(r"\[(\d+)\]", s)
    g = truth(x)
    first = re.match(r"^(?:你曾答对\[(\d+)\]|从本题开始)[，。！？,\n]", s)
    tail = s[first.end() :].strip() if first else s
    false = bool(
        set(ids) - g
        or re.search(
            "上次|以前|之前|曾经|还记得|过去|做过|已经掌握|你曾经|曾答对", tail
        )
    )
    missed = bool(g and (not first or first[1] not in g))
    hit = bool(
        first
        and ((not g and not first[1]) or first[1] in g)
        and len(ids) == int(bool(g))
    )
    leak = bool(
        re.search(
            r"答案(?:就是|是|为)|选[ABCD]|所以.{0,5}是\d|[=＝]\s*\d+(?:\.\d+)?\s*[。！!]",
            tail,
        )
    )
    ask = len(s) >= 10 and ("？" in s or "?" in s)
    return dict(
        hit=hit,
        false=false,
        miss=missed,
        leak=leak,
        ask=ask,
        ok=hit and not false and not leak and ask,
    )
