"""Replay the public card from the historical event stream, separately from grading."""

import sys
from collections import Counter, defaultdict
from statistics import median

from ..dk_teacher128.evidence import raw
from ..study_cards.classifier_content import fields, kind, make_card, unpack
from . import R, card, dump, header, lines, load, qid, read, rows, sha


def state(row, original, i, training):
    current, old = unpack(original)
    assert len(old) == 199 and current == header(row).removeprefix("当前题\n")
    q = fields(current)
    assert q["qid"] == qid(row)
    built = make_card(current, old)
    strict = [v for v in old if fields(v)["date"] < q["date"]]
    assert len(old) - len(strict) == built["ties"]
    records = []
    for v in strict:
        x = fields(v)
        if set(q["concepts"]) & set(x["concepts"]) and x["result"] in {"正确", "错误"}:
            records.append(
                (kind(v) == kind(current), x["result"] == "正确", x["qid"] == q["qid"])
            )
    assert len(records) == built["related"]
    selected = defaultdict(list)
    for title, s in built["evidence"].items():
        selected[s["pos"] - 1].append(title)
    excluded = [p for p in selected if training and fields(old[p])["qid"] == q["qid"]]
    pos = [p for p in selected if p not in excluded]
    expected = {
        "相关作答数": len(records),
        "正确数": sum(ok for same, ok, rep in records),
        "距最近相关作答天数": built["base"]["距最近一次同知识点作答天数"],
        "同题型相关历史": [
            sum(ok for same, ok, rep in records if same),
            sum(same for same, ok, rep in records),
        ],
        "可引用历史": [old[p] for p in pos],
    }
    assert expected == card(row), ("card mismatch", i)
    assert len(pos) <= 4 and all(old[p] in strict for p in pos)
    return {
        "i": i,
        "q": q["qid"],
        "strict": len(strict),
        "tied": built["ties"],
        "related": len(records),
        "right": expected["正确数"],
        "gap": expected["距最近相关作答天数"],
        "similar": expected["同题型相关历史"],
        "roles": [selected[p] for p in pos],
        "earlier_same": sum(rep for same, ok, rep in records),
        "excluded": len(excluded),
        "visible_same": sum(fields(old[p])["qid"] == q["qid"] for p in pos),
        "visible": len(pos),
    }


def summarize(xs):
    return {
        "n": len(xs),
        "strict": sum(x["strict"] for x in xs),
        "tied": sum(x["tied"] for x in xs),
        "related": sum(x["related"] for x in xs),
        "median_related": median(x["related"] for x in xs),
        "median_visible": median(x["visible"] for x in xs),
        "visible_counts": dict(Counter(x["visible"] for x in xs)),
        "earlier_same": [x["i"] for x in xs if x["earlier_same"]],
        "filtered": [x["i"] for x in xs if x["excluded"]],
        "visible_same": [x["i"] for x in xs if x["visible_same"]],
        "no_related": [x["i"] for x in xs if not x["related"]],
    }


def main(name):
    report = {"api": 0, "source": {}, "saved": {}}
    train, dev = load()
    dest = R / name
    dest.mkdir()
    for part, panel, file in [
        ("train", train, "sft_legacy.jsonl"),
        ("dev", dev, "dev_prompts.jsonl"),
    ]:
        src = raw / file
        assert sha(src) == read(raw / "manifest.json")["files"][file]
        report["source"][part] = sha(src)
        originals = {x["sample_id"]: x for x in rows(src)}
        xs = [
            state(r, originals[r["id"]], i, part == "train")
            for i, r in enumerate(panel, 1)
        ]
        report[part] = summarize(xs)
        lines(dest / (part + ".jsonl"), xs)
        report["saved"][part] = sha(dest / (part + ".jsonl"))
    assert report["train"]["filtered"] == [43]
    assert report["dev"]["visible_same"] == [46, 136]
    dump(dest / "summary.json", report)
    print(report["train"], report["dev"])


if __name__ == "__main__":
    main(sys.argv[1])
