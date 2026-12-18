"""Exploratory Q2 timing policy. No new grades. Zero denotes the current record, never teaching evidence."""

import re
from pathlib import Path

from .audit import numeric
from .experiment import data, dump, inputs, lines, packet, src, start
from .memory import ID, fields, solve


def scopes(question, current, hist):
    events = [(i, fields(s), s) for i, s in enumerate(hist, 1)]
    a = solve(question, events + [(0, fields(current), current)])
    if (
        not a
        or a["op"] not in ("count", "ids", "count_ids", "count_first")
        or ID.search(question)
        or re.search(
            "历史作答中.*不含|当前题之前|不包括|仅历史|仅限历史|排除|除去|之前|以前|截至",
            question,
        )
    ):
        return (a, a)
    b = solve(question, events + [(len(hist) + 1, fields(current), current)])
    if not b:
        return a, a
    b["positions"] = [0 if i == len(hist) + 1 else i for i in b["positions"]]
    return a, b


def check(panel):
    eligible = [
        r
        for r in panel
        if r["history"]
        and r["history"]["op"] in ("count", "ids", "count_ids", "count_first")
    ]
    diff = [r for r in eligible if r["history"] != r["with_current"]]

    def hits(k):
        return sum(numeric(r[k]["answer"]) == numeric(r["ref"]) for r in diff)

    return {
        "all": len(panel),
        "eligible": len(eligible),
        "vary": len(diff),
        "history": hits("history"),
        "with_current": hits("with_current"),
    }


def run(out):
    R, raw = inputs()
    answers = []
    for r, p in zip(R, raw, strict=True):
        question = r["queries"][1]
        a, b = scopes(question, *packet.tb.cc.unpack(p))
        answers.append(
            {
                "id": r["id"],
                "qid": r["qid"],
                "question": question,
                "history": a,
                "with_current": b,
            }
        )
    lines(out / "blind.jsonl", answers)
    for r, p in zip(answers[:420], raw[:420], strict=True):
        r["ref"] = data.assistant_target(p)["memory"][1]["answer"]
    fit = check(answers[:420])
    selected = "with_current" if fit["with_current"] > fit["history"] else "history"
    dump(
        out / "config.json",
        {
            "ids": [r["id"] for r in answers],
            "train": fit,
            "selected": selected,
            "api_calls": 0,
            "code": data.digest(Path(__file__)),
        },
    )
    gold = [
        {"sample_id": p["sample_id"], "target": data.assistant_target(p)}
        for p in raw[420:560]
    ] + data.read_jsonl(src / data.DEV_REFERENCES)
    for r, g in zip(answers[420:], gold, strict=True):
        assert r["id"] == g["sample_id"]
        r["ref"] = g["target"]["memory"][1]["answer"]
    lines(out / "paired.jsonl", answers)
    z = {"train": fit, "stage": check(answers[420:560]), "dev": check(answers[560:])}
    dump(out / "summary.json", z)
    print(z)


if __name__ == "__main__":
    start(run)
