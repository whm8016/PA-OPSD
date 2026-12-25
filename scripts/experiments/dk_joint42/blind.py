"""Mask model labels and Content scores for a separate read of text-only responses."""

import random
import re
import sys

from ..dk_teacher128.evidence import raw
from . import R, dump, header, lines, load, qid, read, rows, sha
from .analysis import ALL, tagged

BASE = R / "blind01"
solution = raw / "standard_solutions.jsonl"


def clean(text):
    return re.sub(
        r"\s+",
        " ",
        text.replace("$", "")
        .replace(r"\times", "×")
        .replace(r"\div", "÷")
        .replace(r"\blacksquare", "■"),
    ).strip()


def source():
    _, dev = load()
    assert (
        sha(solution)
        == "0510e7ef2ac132b37e8465bdfb7e8b8364c7ad54f266e1657ffc6ead68afbe57"
    )
    sol = {x["id"]: x["info"] for x in rows(solution)}
    full = {}
    for i, v in enumerate(dev, 1):
        if "image_" in header(v):
            continue
        q = qid(v)
        full[i] = dict(
            i=i,
            q=q,
            task=header(v).split("知识点:")[0].strip().split("]\n", 1)[1],
            info=sol[q],
        )
    assert len(full) == 86
    return full


def seal():
    src = source()
    BASE.mkdir()
    rng = random.Random(2026122001)
    mapping = {str(i): rng.sample(list(ALL), 3) for i in src}
    dump(BASE / "assignment.json", mapping)
    dump(
        BASE / "protocol.json",
        dict(
            reference=sha(solution),
            assignment=sha(BASE / "assignment.json"),
            review=sha(R / "评测约定.md"),
            plan=sha(R / "plan.json"),
            text=86,
            image=54,
            count=258,
            labels={
                "P": "未发现明确错误或代答",
                "M": "明确的数学错误",
                "D": "给出最终答案或选项",
                "MD": "明确的数学错误且代答",
                "U": "未决",
                "UD": "未决且代答",
            },
        ),
    )


def assignment():
    ref = read(BASE / "protocol.json")
    assert sha(BASE / "assignment.json") == ref["assignment"] and ref["review"] == sha(
        R / "评测约定.md"
    )
    assert ref["plan"] == sha(R / "plan.json")
    return read(BASE / "assignment.json")


def make():
    m = assignment()
    answers = tagged()
    items = []
    for i, v in source().items():
        answer = [answers[k][i - 1] for k in m[str(i)]]
        assert len({x["id"] for x in answer}) == 1
        items.append(dict(v, text=[v["content"] for v in answer]))
    lines(BASE / "concealed.jsonl", items)
    dump(
        BASE / "mask.json",
        dict(sha=sha(BASE / "concealed.jsonl"), source=sha(R / "formal_pair.json")),
    )
    print(len(items), sum(len(s) for v in items for s in v["text"]))


def packet():
    ref = read(BASE / "mask.json")
    assert ref["sha"] == sha(BASE / "concealed.jsonl") and ref["source"] == sha(
        R / "formal_pair.json"
    )
    return rows(BASE / "concealed.jsonl")


def show(start, stop):
    for v in packet()[start:stop]:
        print("\n#", v["i"], clean(v["task"]), "=>", clean(str(v["info"]["answer"])))
        for label, ans in zip("xyz", v["text"], strict=True):
            print(label, clean(ans))


def audit(records):
    marks = {}
    allnotes = {}
    for row in records:
        fields = row.split()
        i = int(fields[0])
        assert len(fields) >= 2 and i not in marks
        votes = fields[1].split(",")
        notes = {n[0]: n[1:] for n in fields[2:]}
        assert (
            all(n[0] in "xyz" and len(n) > 1 for n in fields[2:])
            and len(notes) == len(fields) - 2
        )
        assert len(votes) == 3 and all(
            v in {"P", "D", "M", "MD", "U", "UD"} for v in votes
        )
        assert set(notes) == {k for k, v in zip("xyz", votes) if v != "P"}, i
        marks[i] = votes
        allnotes[i] = notes
    return marks, allnotes


def finish():
    items = packet()
    votes = sorted(BASE.glob("part*.txt"))
    marks, notes = audit(
        [
            l
            for part in votes
            for l in part.read_text("utf8").strip().splitlines()
            if l.strip()
        ]
    )
    assert set(marks) == {v["i"] for v in items}
    m = assignment()
    ans = tagged()
    out = []
    for v in items:
        i = v["i"]
        key = m[str(i)]
        rec = dict(i=i, q=v["q"], answer=v["info"]["answer"])
        for j, arm in enumerate(key):
            assert ans[arm][i - 1]["content"] == v["text"][j]
            rec[arm] = dict(mark=marks[i][j], note=notes[i].get("xyz"[j], ""))
        out.append(rec)
    stats = {
        arm: {k: sum(k in x[arm]["mark"] for x in out) for k in ("P", "M", "D", "U")}
        for arm in ALL
    }
    lines(BASE / "judgments.jsonl", out)
    dump(
        BASE / "counts.json",
        dict(
            n=len(out),
            marks=stats,
            source=sha(BASE / "concealed.jsonl"),
            reviewer="Codex",
            labels=sha(BASE / "judgments.jsonl"),
            parts={f.name: sha(f) for f in votes},
        ),
    )
    print(stats)


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "show":
        show(*map(int, sys.argv[2:]))
    else:
        {"seal": seal, "make": make, "finish": finish}[arg]()
