"""Executable answers and evidence certificates for structured public queries."""

import re
from datetime import time
from pathlib import Path

from scripts.experiments.training_free_memory.evidence_executor import DATE, QUOTES

from .experiment import data, dump, inputs, lines, packet, root, src, start
from .features import fields

memory_root = root / "memory_budget_paper/gpu_run1"
ID = re.compile(
    r"\[\s*(?:ID[ :：]*)?(\d+)\s*\]|(?:ID|题号|编号)\s*(?:为|[:：])?\s*(\d+)",
    re.IGNORECASE,
)
CLOCK = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?")


def solve(q, records):
    """Only answer when the query content binds a finite operator; otherwise defer."""

    def answer(op, value, positions):
        return {"op": op, "answer": value, "positions": positions}

    ids = {a or b for a, b in ID.findall(q)}
    if re.search(
        r"跨度|多久|多长时间|几个(?:月|小时|星期)|时间差|出现了几次|姓名|人物|具体解法|时间顺序以外|哪天|几天|(?<!\d)前[一二三四五六七八九十]+[个题条道]",
        q,
    ):
        return
    if re.search(
        r"从.{0,12}开始|去重|时间点|每个|各自|(?:\]|\d)\s*(?:至|到|~|—)\s*\[|分别有|分别是多少|每道|不同的题目|是否|选出的|选了|选了哪|选项.{0,6}[、和及,，]|个时间|几个知识点",
        q,
    ):
        return
    if re.search(r"\d{4}年(?!\d+月)", q):
        return
    if ids and not ids.issubset({h["qid"] for _, h, _ in records}):
        return
    dates = [f"{int(y):04}-{int(m):02}-{int(d):02}" for y, m, d in DATE.findall(q)]
    if len(dates) > 2 or re.search(
        r"最近|过去|前后各|倒数|最早|最后|排除|除了|不包括|平均|比例|正确率|准确率|百分|分别有|各有|相邻|连续|间隔|第几|时长",
        q,
    ):
        return
    events = [
        (i, h, s)
        for i, h, s in records
        if (i or h["qid"] in ids) and (not ids or h["qid"] in ids)
    ]
    if not events:
        return
    if len(dates) == 2 and not re.search(r"至|到|期间|之间", q):
        return
    if dates:
        events = [
            (i, h, s)
            for i, h, s in events
            if dates[0] <= h["date"].date().isoformat() <= dates[-1]
        ]
    elif re.search(r"\d+月|\d+日", q):
        return
    try:
        clocks = [time(int(h), int(m), int(s or 0)) for h, m, s in CLOCK.findall(q)]
    except ValueError:
        return
    if len(clocks) > 2 or (clocks and len(dates) != 1):
        return
    if clocks:

        def time_filter(t):
            if len(clocks) == 2:
                return clocks[0] <= t <= clocks[1]
            if "之前" in q or "以前" in q:
                return t < clocks[0]
            if "之后" in q or "以后" in q:
                return t > clocks[0]
            return t == clocks[0]

        events = [(i, h, s) for i, h, s in events if time_filter(h["date"].time())]
    elif re.search("之前|之后|以前|以后", q):
        return
    if not events:
        return
    if (
        len(ids) == 1
        and len(events) == 1
        and not re.search(
            "所有|一共|总共|按顺序|分别|共同|总数|合计|统计|结果及|列出.*题号", q
        )
    ):
        i, h, s = events[0]
        # A compound request must never be overwritten by a single-field extraction.
        asks = [
            r"答题结果|作答结果|回答结果|是正确还是错误",
            r"知识点|考点",
            r"题目原文|题干|题目内容|完整算式",
            r"选项\s*[A-D]|[A-D]\s*选项",
            r"作答时间|答题时间|提交时间",
        ]
        if sum(bool(re.search(pattern, q)) for pattern in asks) > 1:
            return
        opt = re.search(r"选项\s*([A-D])|([A-D])\s*选项", q)
        if opt and not re.search("正确|选出|选择了|是否|为什么|答案", q):
            key = opt[1] or opt[2]
            m = re.search(
                r"(?:^|[;；]\s*)" + key + r"[:：]\s*(.+?)(?=[;；]\s*[A-D][:：]|$)",
                s,
                re.MULTILINE,
            )
            if m and "image_" not in m[1]:
                return answer("option", m[1].strip(), [i])
        if re.search(r"答题结果|作答结果|回答结果|是正确还是错误", q) and not re.search(
            r"并|同时|时间是|选项|多少|具体答案|内容|原文|知识点|题干|算式|分别|以及", q
        ):
            return answer("result", h["result"], [i])
        if re.search(
            r"知识点.{0,12}(哪些|列出|是什么|写出)|列出.{0,12}知识点", q
        ) and not re.search("第|正确|错误|题干|分别|几|最后", q):
            return answer("concepts", ", ".join(h["concepts"]), [i])
        if re.search(r"作答时间|答题时间|提交时间", q) and not re.search(
            "和|并|是否|结果|间隔", q
        ):
            return answer("time", h["date"].strftime("%m/%d/%Y %H:%M:%S"), [i])
        if re.search(
            r"(?:完整|原文).{0,5}(?:题干|题目内容)|题干.{0,6}(?:全文|完整|原文)", q
        ) and not re.search("是否|选项|并|知识点", q):
            body = s.split("\n", 1)[1].split("\n知识点:")[0]
            if "image_" not in body and body.startswith("填空:"):
                return answer("body", body, [i])
    # Only aggregate records, never numbers inside word problems.
    count = bool(
        re.search(r"几[道题次个条]|多少[道题次个条]|次数|题数|总数|数量|一共多少", q)
    )
    listing = bool(
        re.search(
            r"(?:列出|写出|哪些|哪几个|给出).{0,18}(?:ID|编号|题号)|(?:ID|编号|题号).{0,8}(?:哪些|分别是什么)|分别是哪|分别为哪",
            q,
            re.IGNORECASE,
        )
    )
    listing = listing or bool(
        re.search(
            r"(?:数量|总数|次数).{0,8}(?:及|和).{0,9}(?:ID|题号|编号)|(?:ID|编号|题号).{0,4}是什么|(?:列出|请写出).{0,36}(?:题号|编号|ID)",
            q,
            re.IGNORECASE,
        )
    )
    if re.search(
        "及.{0,5}结果|和.{0,4}结果|结果分别|结果是什么|说明.{0,6}结果|一一对应|正误|选出|时间和|时间及|列举|分别列|哪一类|题目内容|哪一题最|几种",
        q,
    ):
        return
    if not (count or listing) or re.search(
        r"是否|为什么|解法|时刻|时间戳|对应的知识点|分别是哪些知识点|分别是多少|错误答案|题干|具体内容|选项|第[一二三\d]|除了|至少|唯一|各自|其中",
        q,
    ):
        return
    if (
        re.search("知识点|考点", q)
        and "列出" in q
        and re.search(r"列出.{0,12}(?:对应|及|和|其)知识点", q)
    ):
        return
    tags = set(QUOTES.findall(q)) - {"正确", "错误", "做对", "做错"}
    if tags:
        if not all(any(tag in h["concepts"] for _, h, _ in events) for tag in tags):
            return
        events = [
            e
            for e in events
            if (
                bool(tags.intersection(e[1]["concepts"]))
                if "或" in q
                else tags.issubset(e[1]["concepts"])
            )
        ]
    elif re.search("涉及|包含|知识点|属于|关于|相关|有关|题型", q):
        return
    if not (dates or tags or len(ids) > 1) or not events:
        return
    good = bool(re.search("正确|做对|答对", q))
    bad = bool(re.search("错误|答错|做错|错题", q))
    if good and bad:
        return
    if not re.search(r"题目|记录|作答|答题|回答|题号|道题|答对|做对|答错|做错", q):
        return
    if len(ids) == 1:
        return
    if good or bad:
        events = [e for e in events if e[1]["result"] == ("正确" if good else "错误")]
    if not events:
        return
    pos = [i for i, _, _ in events]
    vals = ", ".join("[" + h["qid"] + "]" for _, h, _ in events)
    if listing and re.search("及结果|及其结果|和结果|作答情况", q):
        return
    top = re.search(r"前\s*(\d+)\s*[条题道个]", q)
    if top and listing and count:
        k = int(top[1])
        return answer(
            "count_first",
            f"{len(pos)}道，前{k}个为"
            + ", ".join("[" + h["qid"] + "]" for _, h, _ in events[:k]),
            pos,
        )
    if count and listing:
        return answer("count_ids", f"{len(pos)}道，题号为" + vals, pos)
    if count:
        return answer("count", str(len(pos)), pos)
    return answer("ids", vals, pos)


def revise(queries, current, hist, baseline):
    records = [(i, fields(s), s) for i, s in enumerate(hist, 1)] + [
        (0, fields(current), current)
    ]
    if len(baseline) != 3:
        return baseline, []
    after = list(baseline)
    edits = []
    for k, (q, prev) in enumerate(zip(queries, baseline, strict=True)):
        plan = solve(q, records)
        if (
            not plan
            and not re.search(
                r"[A-D][:：]|但是|然而|不过|可以推|因此|所以|[；;]|没有记录", prev
            )
            and re.search(
                r"无法(?:确定|得知|判断|回答|推断|获知)|未(?:提及|提供|明确|给出|记录|说明|显示|涉及)|没有(?:提到|提供|明确|给出|记录|说明|显示)|^未知[。.]?$|信息不足",
                prev,
            )
        ):
            plan = {"answer": "Unknown", "op": "normalize_abstain", "positions": []}
        if plan and plan["answer"] != prev:
            after[k] = plan["answer"]
            edits.append(dict(k=k, **plan))
    return after, edits


def run(out):
    R, raw = inputs()
    ids = [r["id"] for r in R[420:]]
    paths = [
        memory_root / (s + "/system/predictions.jsonl") for s in ["transfer_temporal"]
    ] + [memory_root / "system/adaptive/predictions.jsonl"]
    prior = [p for path in paths for p in data.read_jsonl(path)]
    cache = {p["_key"]: p for p in prior}
    assert len(cache) == len(prior) == 700 and set(ids) <= cache.keys()
    queries = {
        p["_key"]: [m["query"] for m in p["memory"]]
        for p in data.read_jsonl(memory_root / "adaptive/queries.jsonl")
    }
    dump(
        out / "config.json",
        {
            "ids": ids,
            "code": data.digest(Path(__file__)),
            "fallback": {str(p): data.digest(p) for p in paths},
            "judge_calls": 0,
        },
    )
    result = []
    for i, (r, p) in enumerate(zip(R[420:], raw[420:], strict=True)):
        if i >= 140:
            assert queries[r["id"]] == r["queries"]
        b = cache[r["id"]]
        before = [x["answer"] for x in b.get("memory", [])]
        assert len(before) == 3 and b.get("diagnosis")
        cur, h = packet.tb.cc.unpack(p)
        after, edits = revise(r["queries"], cur, h, before)
        result.append(
            {
                "id": r["id"],
                "qid": r["qid"],
                "q": r["queries"],
                "before": before,
                "after": after,
                "edits": edits,
            }
        )
    lines(out / "blind.jsonl", result)
    gold = {
        p["sample_id"]: p["target"] for p in data.read_jsonl(src / data.DEV_REFERENCES)
    }
    gold.update({p["sample_id"]: data.assistant_target(p) for p in raw[420:560]})
    for row in result:
        row["ref"] = [x["answer"] for x in gold[row["id"]]["memory"]]
        for key in ["before", "after"]:
            row[key + "_exact"] = [
                " ".join(x.split()) == " ".join(y.split())
                for x, y in zip(row[key], row["ref"], strict=True)
            ]
    lines(out / "paired.jsonl", result)
    report = {}
    for name, rows in [("stage", result[:140]), ("dev", result[140:])]:
        report[name] = {
            k: [sum(r[k + "_exact"][j] for r in rows) for j in range(3)]
            for k in ("before", "after")
        }
        report[name]["edits"] = [
            sum(r["before"][k] != r["after"][k] for r in rows) for k in range(3)
        ]
    dump(out / "summary.json", report)
    print(report)


if __name__ == "__main__":
    start(run)
