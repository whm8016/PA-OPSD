"""Resolve explicit history numbers against the prior raw records. Never sends requests."""

import re
import sys

from . import (
    ARMS,
    O,
    R,
    card,
    dump,
    header,
    lines,
    load,
    qid,
    read,
    rows,
    sha,
)

raw = O / "gold_evidence_first/inputs_v1"


def date(block):
    return block.rsplit("\n时间: ", 1)[1].splitlines()[0].strip()


def result(block):
    return block.rsplit("结果: ", 1)[-1].strip()


def evidence(x, full):
    history, current = full.split("### MEMORY QUERIES")[0].split("### CURRENT QUESTION")
    now = date(header(x))
    assert date(current) == now and current.strip().startswith("[" + qid(x) + "]")
    old = [h.strip() for h in re.split(r"(?m)(?=^\[\d+\]\s*$)", history)[1:]]
    prior = [h for h in old if date(h) < now]
    visible = card(x)["可引用历史"]
    for h in visible:
        assert any(
            b.splitlines()[0] == h.splitlines()[0]
            and date(h) == date(b)
            and result(h) == result(b)
            for b in prior
        )
    return dict(
        prior=prior,
        same=sum(date(h) == now for h in old),
        later=sum(date(h) > now for h in old),
        visible=visible,
    )


def labels(x, ev, s):
    refs = set(re.findall(r"[\[【]\s*([0-9]+)\s*[\]】]", s)) - {qid(x)}
    visible = {h.splitlines()[0].strip("[]") for h in ev["visible"]}
    prior = {h.splitlines()[0].strip("[]") for h in ev["prior"]}
    outside = refs - visible
    return dict(
        n=len(refs),
        visible=sorted(visible & refs),
        outside=sorted(outside),
        recoverable=sorted(outside & prior),
        absent=sorted(outside - prior),
        wrong_only=sorted(
            k
            for k in refs & prior
            if all(
                result(h) == "错误" for h in ev["prior"] if h.startswith("[" + k + "]")
            )
        ),
    )


def summarize(a):
    return {k: sum(bool(x[k]) for x in a) for k in a[0]}


def run(dev):
    assert (
        sha(raw / "manifest.json")
        == "4b7b40c22d66b22872e5d9be1bf168c4329cf480b29eb4c10f338b96d6178598"
    )
    name = "dev_prompts" if dev else "sft_legacy"
    data = rows(raw / (name + ".jsonl"))
    origin = {x["sample_id"]: x["messages"][1]["content"] for x in data}
    xs = load()[int(dev)]
    ev = [evidence(x, origin[x["id"]]) for x in xs]
    print(
        "ties and later",
        sum(e["same"] > 0 for e in ev),
        sum(e["later"] > 0 for e in ev),
    )
    stats = dict(
        same_time_people=sum(e["same"] > 0 for e in ev),
        later_people=sum(e["later"] > 0 for e in ev),
        source=sha(raw / (name + ".jsonl")),
    )
    by = [dict(id=x["id"], qid=qid(x)) for x in xs]
    for tag in ARMS if dev else ("continue", "draft", "demo"):
        path = R / (tag + "01/result/responses.jsonl" if dev else tag + ".jsonl")
        ans = rows(path)
        assert [z["id"] for z in ans] == [x["id"] for x in xs]
        ls = [labels(x, e, y["content"]) for x, e, y in zip(xs, ev, ans)]
        for v, z in zip(by, ls):
            v[tag] = z
        stats[tag] = summarize(ls)
        print(tag, stats[tag])
    name = "history_dev" if dev else "history_fit"
    if not (R / (name + ".json")).exists():
        dump(R / (name + ".json"), stats)
        lines(R / (name + ".jsonl"), by)
    assert read(R / (name + ".json")) == stats


if __name__ == "__main__":
    run("dev" in sys.argv)
