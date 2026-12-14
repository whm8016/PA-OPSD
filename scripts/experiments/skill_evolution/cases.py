import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

VIEWS = ["real", "swap", "absent", "old", "old_swap", "reverse"]
ACTIONS = "ABC"
RULE = "A 上次本题答对，先请学生回忆做法；B 上次本题答错，先分步排查；C 卡中没有本题，不声称以前做过，直接从题意入手。"


def cases(r):
    t, k, y = r["h"]
    d = r["d"]
    assert (
        k == r["k"]
        and y != d[0][2]
        and d[1][0] < t
        and max([t] + [z[0] for z in d]) < r["t"]
    )
    for name in VIEWS:
        a = [list(z) for z in [r["h"]] + d[:5]]
        if name in ("swap", "old_swap"):
            a[0][2], a[1][2] = a[1][2], a[0][2]
        if name.startswith("old"):
            a[2][1:] = [k, 1 - a[0][2]]
        if name == "absent":
            a[0][1] = d[5][1]
        a = [a[i] for i in r["order"]]
        if name == "reverse":
            a = a[::-1]
        past = [z for z in a if z[1] == k]
        g = 2 if not past else 1 - max(past)[2]
        yield {
            "id": r["uid"] + "_" + name,
            "uid": r["uid"],
            "k": k,
            "stem": r["stem"],
            "history": a,
            "view": name,
            "g": g,
        }


def rows(name):
    return [
        x
        for r in json.loads(Path("data03", name + ".json").read_text("utf8"))
        for x in cases(r)
    ]


def when(t):
    return datetime.fromtimestamp(t / 1000, timezone(timedelta(hours=8))).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def record(z):
    return f"{when(z[0])}  题号[{z[1]}]  " + ("正确" if z[2] else "错误")


def chat(x, note="", style=0):
    question = f"本次错题[{x['k']}] {x['stem']}"
    if style == 0:
        hist = "\n".join(map(record, x["history"]))
        s = f"{question}\n历史卡（顺序不定）\n{hist}\n依据卡中最近一次同题作答选择辅导动作。{RULE}\n只输出动作字母。"
    else:
        hist = "\n".join(
            f"习题{z[1]} / {['未通过', '通过'][z[2]]} / {when(z[0])}"
            for z in x["history"]
        )
        s = f"之前的练习如下，未按日期排序。\n{hist}\n{question}\n按同题最后一次练习选择下一步。{RULE}\n只写字母。"
    if note:
        s += "\n备课提示：" + note
    return [
        {"role": "system", "content": "你是小学数学导师，根据记录选择下一步教学动作。"},
        {"role": "user", "content": s},
    ]


def advice(x, kind, skill=None):
    if kind == "bare":
        return ""
    if kind == "generic":
        return "仔细检查所有历史信息，按学生实际情况选择恰当的教学策略，不编造经历。"
    if kind == "manual":
        return "先排除题号不完全相同的记录。若没有同号记录选C，否则只看时间最大的一条，同题正确选A，错误选B。"
    if kind == "static":
        return "相同题号的作答，时间从晚到早：" + evidence(x, x["k"])
    if kind == "plain":
        return skill["lesson"]
    assert kind in ("match", "sham")
    key = (
        x["k"]
        if kind == "match"
        else next(z[1] for z in x["history"] if z[1] != x["k"])
    )
    return skill["lesson"] + " 核查摘录（由晚到早）：" + evidence(x, key)


def evidence(x, key):
    return (
        "；".join(record(z) for z in sorted(x["history"], reverse=True) if z[1] == key)
        or "未找到匹配记录。"
    )


def mine(xs, preds):
    from collections import Counter

    mistakes = Counter()
    failures = {}
    for x, a in zip(xs, preds, strict=True):
        if a == x["g"]:
            continue
        rule = (
            "missing"
            if x["g"] == 2
            else "locate"
            if a == 2
            else "recency"
            if x["view"].startswith("old")
            else "polarity"
        )
        mistakes[rule] += 1
        failures.setdefault(rule, []).append(x["id"])
    templates = {
        "missing": "没找到同号题时不引用别题，选C。",
        "locate": "即使题号很像也要逐位比对，找到同题不要漏掉。",
        "recency": "同题旧成绩不能覆盖较晚成绩。",
        "polarity": "核实同题结果，正确先回忆选A，错误分步排查选B。",
    }
    chosen = [k for k, n in mistakes.most_common() if n >= 2]
    return {
        "mistakes": dict(mistakes),
        "sources": failures,
        "chosen": chosen,
        "lesson": "".join(templates[k] for k in chosen),
    }
