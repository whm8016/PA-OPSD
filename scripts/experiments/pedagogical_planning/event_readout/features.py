"""Turn each public problem into aligned events. Labels never enter this module."""

import itertools
import re
from collections import Counter
from datetime import date

import numpy as np

from scripts.experiments.diagnoser_evidence.evidence import fields

id_pattern = re.compile(
    r"\[\s*(?:ID[ :：]*)?(\d+)\s*\]|(?:ID|题号|编号)\s*(?:为|[:：])?\s*(\d+)",
    re.IGNORECASE,
)
dates = re.compile(r"(20\d\d)[年./-](\d{1,2})[月./-](\d{1,2})")
clock = re.compile(r"(\d{1,2}):(\d\d)(?::(\d\d))?")
ops = re.compile(
    r"扩大|缩小|余数|平均|相同|同时|增加|减少|差|和|倍|比|至少|至多|最大|最小|面积|周长|相遇|追及|速度|时间|正好|恰好|剩|共|几种|多少种|[+\-×÷=]|\\times|\\div"
)


def ids(text):
    return [a or b for a, b in id_pattern.findall(text)]


def grams(s):
    s = re.sub(r"[^\u4e00-\u9fff\dA-Za-z]", "", s)
    return set(itertools.pairwise(s))


def event(t):
    v = fields(t)
    assert v["date"] and v["result"] in ("正确", "错误")
    v["ok"] = int(v["result"] == "正确")
    v["body"] = t.split("\n", 1)[1].rsplit("\n知识点:", 1)[0].strip()
    v["tags"] = set(v["concepts"])
    v["grams"] = grams(v["body"])
    v["ops"] = set(ops.findall(v["body"]))
    return v


def unpack(text):
    h, t = text.removeprefix("### INTERACTION HISTORY\n").split(
        "\n\n### CURRENT QUESTION\n"
    )
    c, q = t.split("\n\n### MEMORY QUERIES\n")
    hist = [event(v) for v in re.split(r"\n\n(?=\[\d+\]\n)", h)]
    cur = event(c)
    qs = re.split(r"(?m)^- Q[123]:\s*", q.split("\n\nAnalyze")[0])[1:]
    assert len(hist) == 199 and len(qs) == 3 and not cur["ok"]
    assert all(v["date"] <= w["date"] for v, w in zip(hist, hist[1:] + [cur]))
    return hist, cur, [v.strip() for v in qs]


def timing(q):
    ds = [date(int(a), int(b), int(c)) for a, b, c in dates.findall(q)]
    ts = [(int(a), int(b), int(c or 0)) for a, b, c in clock.findall(q)]

    def ok(d):
        if ds and not (min(ds) <= d.date() <= max(ds)):
            return False
        if not ts:
            return True
        now = (d.hour, d.minute, d.second)
        if len(ts) > 1:
            return min(ts) <= now <= max(ts)
        if re.search("之前|以前|早于", q):
            return now < ts[0]
        if re.search("之后|以后|晚于", q):
            return now > ts[0]
        return ts[0] == now or (
            ts[0][2] == 0 and now[:2] == ts[0][:2] and q.count(":") == 1
        )

    return bool(ds or ts), ok


def query(q, events):
    numbers = set(ids(q))
    has_time, inside = timing(q)
    # Longest knowledge name(s) in the question. No reference access.
    tags = set().union(*(e["tags"] for e in events))
    tags = {s for s in tags if len(s) > 1 and s in q}
    tags = {s for s in tags if not any(s in z and s != z for z in tags)}
    yes = bool(re.search("答对|正确|做对|全对", q))
    no = bool(re.search("答错|错误|做错|不正确", q))
    use = yes != no
    g = grams(q)
    x = []
    for i, e in enumerate(events):
        j = i == len(events) - 1
        match = len(g & e["grams"])
        x.append(
            [
                bool(numbers),
                e["qid"] in numbers,
                has_time,
                has_time and inside(e["date"]),
                bool(tags),
                bool(tags & e["tags"]),
                use,
                use and e["ok"] == yes,
                j,
                match / 10,
                match / max(1, len(e["grams"])),
                e["ok"],
            ]
        )
    return np.array(x, dtype=np.float32)


def comparison(h, c, items):
    it = items[c["qid"]]
    m = it["math"] or {}
    path = set(it["leaves"])
    rows = []
    for e in h:
        days = (c["date"] - e["date"]).total_seconds() / 86400
        old = items[e["qid"]]
        n = old["math"] or {}
        common = e["tags"] & c["tags"]
        match = len(e["grams"] & c["grams"])
        rows.append(
            [
                0,
                0,
                0,
                0,
                1,
                bool(common),
                0,
                0,
                0,
                match / 10,
                match / max(1, len(e["grams"])),
                e["ok"],
                np.log1p(days) / 6,
                days < 1,
                days <= 4,
                days == 0,
                len(common) / max(1, len(c["tags"])),
                e["qid"] == c["qid"],
                bool(path.intersection(old["leaves"])),
                it["cluster"] == old["cluster"],
                len(e["ops"] & c["ops"]) / max(1, len(c["ops"])),
                bool(n and m),
                bool(m and n and n["op"] == m["op"]),
                bool(m and n and n["relation"] == m["relation"]),
            ]
        )
    return np.array(rows, dtype=np.float32)


def summary(h, c):
    relevant = [e for e in h if c["tags"] & e["tags"]]
    correct = [e for e in relevant if e["ok"]]
    n, k = len(relevant), len(correct)
    rate = k / n if n else -1

    def days(events):
        return (c["date"] - events[-1]["date"]).days if events else -1

    gap = days(correct)
    recent = days(relevant)
    batches = Counter(e["date"] for e in relevant)
    by_time = Counter(e["date"] for e in correct)
    t = sorted(batches)
    rolling = [by_time[s] / batches[s] for s in t]

    def avg(a):
        return sum(a) / len(a) if a else -1

    return np.array(
        [
            np.log1p(n),
            np.log1p(k),
            rate,
            np.log1p(max(gap, 0)),
            np.log1p(max(recent, 0)),
            n == 0,
            rate < 0.5,
            rate == 0.5,
            rate > 0.8,
            gap > 4,
            avg(rolling[-3:]),
            avg(rolling[:-3]),
            avg([e["ok"] for e in h]),
            len(c["tags"]),
            len(c["body"]) / 100,
            len(c["ops"]),
            int("image_" in c["body"]),
            int("单选:" in c["body"]),
        ],
        dtype=np.float32,
    )


def answers(e):
    stem = e["body"]
    opts = dict(
        re.findall(r"(?:^|\n|;\s*)([A-D]):\s*(.*?)(?=;\s*[A-D]:|$)", stem, re.DOTALL)
    )
    return {
        "status": e["result"],
        "kc": ", ".join(e["concepts"]),
        "time": e["date"].isoformat(),
        "stem": stem.split("\nA:")[0],
        "id": e["qid"],
        **opts,
    }


def render(mode, evs):
    if mode == "unknown" or not evs:
        return "Unknown"
    if mode in ("count", "list", "both", "outcomes"):
        tags = ", ".join("[" + e["qid"] + "]" for e in evs)
        return {
            "count": str(len(evs)) + "道",
            "list": tags,
            "both": f"{len(evs)}道，题号为{tags}",
            "outcomes": "，".join("[" + e["qid"] + "]" + e["result"] for e in evs),
        }[mode]
    return answers(evs[0]).get(mode, "Unknown")
