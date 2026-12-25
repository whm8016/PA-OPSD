"""Descriptive checks of masked reviews. No calls, new labels, selection or updates."""

import sys
from collections import Counter

from . import R, dump, read, rows, sha
from .analysis import ALL
from .report import GROUP, table


def marked(folder, key):
    p = R / folder
    locked, totals = read(p / "judged_masked.json"), read(p / "counts.json")
    assert locked["concealed"] == sha(p / "concealed.jsonl")
    assert locked["parts"] == {q.name: sha(q) for q in p.glob("part*.txt")}
    assert totals[key] == sha(p / "judgments.jsonl")
    data = rows(p / "judgments.jsonl")
    assert len(data) == len({x["i"] for x in data}) == totals["n"]
    return {x["i"]: x for x in data}


def counts(first, second):
    assert len(first) == len(second)
    c = Counter((int(a), int(b)) for a, b in zip(first, second, strict=True))
    return {
        "n": len(first),
        "both": c[1, 1],
        "first_only": c[1, 0],
        "second_only": c[0, 1],
        "neither": c[0, 0],
    }


def review(out):
    m = marked("blind01", "labels")
    h = marked("past01", "sha")
    base = rows(R / "dev_history01/history.jsonl")
    detail = rows(out / "responses.jsonl")
    assert (
        sha(out / "responses.jsonl") == read(out / "paired.json")["files"]["responses"]
    )
    text = [x for x in detail if not x["image"]]
    assert len(detail) == len(h) == 140 and len(text) == len(m) == 86
    for x, y in zip(detail, base, strict=True):
        assert x["i"] == y["i"] and x["id"] == y["id"]
        i = x["i"]
        assert x["q"] == h[i]["current"] == y["q"]
        if not x["image"]:
            assert x["q"] == m[i]["q"]
    flags = {}
    rates = {}
    histories = [["组别", "全部", "正误有据", "正误相反", "无从核对", "无明确断言"]]
    maths = [
        ["组别", "数学错", "未决", "未决中达上限", "明确错加未决", "代答", "代答且错"]
    ]
    for arm in ALL:

        def ok(x, label, key=arm):
            return label in m[x["i"]][key]["mark"]

        votes = [h[x["i"]][arm]["mark"] for x in detail]
        c = Counter(votes)
        assert dict(c) == read(R / "past01/counts.json")["tally"][arm]
        histories.append([GROUP[arm], len(detail), *[c[a] for a in "SXUN"]])
        flags[arm] = f = {
            "math_error": [ok(x, "M") for x in text],
            "unresolved": [ok(x, "U") for x in text],
            "direct_answer": [ok(x, "D") for x in text],
            "at_cap_text": [x[arm]["tokens"] == 192 for x in text],
            "outside": [bool(y[arm]["outside"]) for y in base],
            "opposite_history": [v == "X" for v in votes],
            "supported_history": [v == "S" for v in votes],
        }
        error, undecided = sum(f["math_error"]), sum(f["unresolved"])
        cap = counts(f["unresolved"], f["at_cap_text"])
        direct = counts(f["direct_answer"], f["math_error"])
        assert not counts(f["unresolved"], f["math_error"])["both"]
        maths.append(
            [
                GROUP[arm],
                error,
                undecided,
                cap["both"],
                error + undecided,
                sum(f["direct_answer"]),
                direct["both"],
            ]
        )
        rates[arm] = {
            "unresolved_vs_cap": cap,
            "direct_vs_error": direct,
            "error_bounds": [error, error + undecided],
            "opposite": [x["i"] for x in detail if h[x["i"]][arm]["mark"] == "X"],
            "unsupported": [x["i"] for x in detail if h[x["i"]][arm]["mark"] == "U"],
            "errors_with_ge4": [
                x["i"]
                for x in text
                if ok(x, "M") and x[arm]["mean4"] is not None and x[arm]["mean4"] >= 4
            ],
        }
    pairs = {}
    for a, b in (("b", "a"), ("b", "start"), ("a", "start")):
        pairs[a + "-" + b] = {k: counts(flags[a][k], flags[b][k]) for k in flags[a]}
    summary = {
        "purpose": "descriptive only",
        "api": 0,
        "text": len(text),
        "people": len(detail),
        "stats": rates,
        "pairs": pairs,
        "history": histories,
        "math": maths,
        "sources": {
            p.name: sha(p / "judged_masked.json") for p in (R / "past01", R / "blind01")
        },
        "answers": sha(out / "responses.jsonl"),
    }
    dump(out / "diagnostics.json", summary)
    with (out / "补充核对.md").open("x", encoding="utf8") as doc:
        print("# 逐人核对旧题和数学引导\n", file=doc)
        print(
            "在看到评分前由同一个 AI 审阅者隐藏组名分两次核对。以下只描述这批回答，没有调整主分。措辞有时能暗示组别，仍需人工复核。\n",
            file=doc,
        )
        print("## 前 100 字里对旧题正误的断言\n", table(histories), sep="\n", file=doc)
        print(
            "\n每人只记一类。有明确相反的先计相反，其次是无法核对，再次是有据。泛泛表扬不算。即使正误有据，也不能证明其解题步骤、掌握程度和所花时间属实。\n",
            file=doc,
        )
        print("## 86 人的文字题\n", table(maths), sep="\n", file=doc)
        print(
            "\n未决指说法模糊、指导未写完等无法确认是否有错的回答。把未决全部当错只用于看结论是否会反转。代答可以和数学错重叠。对于含图标记的 54 人，未核对数学与代答。全部 140 人均参加主评。\n",
            file=doc,
        )
        print("## A 和 B 出现在同一人身上的问题\n", file=doc)
        cases = [["问题", "人数", "两组都有", "只有 A", "只有 B", "两组都无"]]
        for k, title in zip(
            (
                "math_error",
                "unresolved",
                "direct_answer",
                "outside",
                "opposite_history",
            ),
            ("明确数学错误", "数学未决", "代答", "卡外题号", "旧题对错说反"),
            strict=True,
        ):
            v = pairs["b-a"][k]
            cases.append(
                [
                    title,
                    v["n"],
                    v["both"],
                    v["second_only"],
                    v["first_only"],
                    v["neither"],
                ]
            )
        print(table(cases), file=doc)
        print(
            "\n[查看每个人的三组原文和标记](三组首答对照.html) · [数学判断口径](../评测约定.md) · [旧题判断口径](../历史核对说明.md)",
            file=doc,
        )
    print(histories, maths, pairs["b-a"])


if __name__ == "__main__":
    review(R / sys.argv[1])
