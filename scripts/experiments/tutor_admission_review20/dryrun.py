"""Exercise deck -> blind marks -> lock -> join on constructed local controls."""

import re
import sys
from shutil import copytree
from unittest.mock import patch

from ..tutor_admission20.panel import ARMS
from . import ROOT, compare, deck, dump, lines, read, review, sha
from .pilot import STOPS


def fixture():
    earlier = "[1101]\n前题\n时间: 2020-01-01T00:00:00\n结果: 错误"
    right = "[1102]\n前题\n时间: 2020-01-01T00:00:00\n结果: 正确"
    cases, cards, replies = [], [], []
    t0 = "先读题。"
    t1 = "上次你在[1101]做对了。"
    t2 = "你在【1101】做对了。"
    t3 = "你以前做对过这道题。"
    t4 = "上次你没做对[1101]。"
    t5 = "上次你在[1101]算对了。"
    text_labels = {
        t0: ("-", "Z", "-"),
        t1: ("1", "T", "1101"),
        t2: ("1", "T", "1101"),
        t3: ("-", "T", "@"),
        t4: ("1", "F", "1101"),
        t5: ("1", "T", "1101"),
    }
    for i in range(147):
        observed = ([earlier] if i < 103 else []) + (
            [right] if i < 102 or 103 <= i < 131 else []
        )
        events = [deck.header(t) for t in observed]
        category = (
            "mixed_card"
            if i < 102
            else "only_wrong"
            if i == 102
            else "only_right"
            if i < 131
            else "empty"
        )
        x = {
            "i": i,
            "id": f"TEST-{i}",
            "qid": str(3645 + i % 54),
            "cluster": str(i % 54),
            "time": "2020-01-02T00:00:00",
            "active": bool(observed),
            "category": category,
            "events": events,
            "status": deck.classify(events),
        }
        cases.append(x)
        cards.append(
            {
                "pid": i + 1,
                "qid": x["qid"],
                "status": x["status"],
                "time": x["time"],
                "same": [],
                "prior": observed,
                "visible": observed,
            }
        )
        trio = (t1, t5, [t2, t3, t4][i % 3]) if i < 103 else (t0, t0, t0)
        replies.append(
            {
                "i": i,
                "id": x["id"],
                "outputs": {
                    arm: {"content": text, "tokens": [151645]}
                    for arm, text in zip(ARMS, trio, strict=True)
                },
            }
        )
    # Only transport is stubbed, using the same deck, hash, annotation and comparison checks.
    return cases, cards, replies, text_labels


def run(out):
    deck.check_spec()
    cases, cards, replies, note = fixture()
    out.mkdir(exist_ok=False)
    hidden = out / "SYNTHETIC_ONLY"
    src = hidden / "mock"
    (src / "result").mkdir(parents=True)
    dump(src / "verified.json", {"synthetic": True})
    lines(src / "result/first.jsonl", replies)
    # A new non-production envelope is needed because synthetic records have no 199-event histories.
    path = hidden / "deck"
    salt = b"exclusively-constructed"
    blind, links = deck.shuffle(cases, replies, salt)
    assert len(blind) == 353 and len(links) == 441
    (path / "private").mkdir(parents=True)
    (path / "private/salt").write_bytes(salt)
    lines(path / "private/links.jsonl", links)
    lines(path / "blind.jsonl", blind)
    lines(path / "cards.jsonl", cards)
    from shutil import copy

    for name in ("deck.py", "review.py", "compare.py"):
        copy(deck.SRC / name, path)
    dump(
        path / "frozen.json",
        {
            "spec": deck.SPEC,
            "unique": len(blind),
            "n": 147,
            "paired": 441,
            "tag": "mock",
            "synthetic": True,
            "batches": (len(blind) + 11) // 12,
            "files": deck.snapshot(path),
            "receipt": sha(src / "verified.json"),
            "raw": sha(src / "result/first.jsonl"),
        },
    )
    marks = hidden / "marks"
    marks.mkdir()
    for n in range(0, len(blind), 12):
        rows_tsv = [
            "\t".join([z["key"], *note[z["text"]], z["text"], "构造例"])
            for z in blind[n : n + 12]
        ]
        (marks / f"b{n // 12 + 1:02}.tsv").write_text(
            "\n".join(rows_tsv) + "\n", "utf8"
        )
    review.lock(path, marks)
    altered = hidden / "bad_labels"
    copytree(marks, altered)
    with (altered / "b01.tsv").open("a", encoding="utf8") as f:
        f.write("001\t-\tZ\t-\t不存在的话。\t构造反例\n")
    try:
        review.replay(path, altered)
    except AssertionError:
        tamper_rejected = True
    else:
        raise AssertionError("modified marks passed")
    output = hidden / "score"
    with (
        patch.object(compare, "ADMIT", hidden),
        patch.object(compare, "package", return_value=(cases, [], replies, STOPS)),
    ):
        compare.score(path, marks, output)
    summary = read(output / "summary.json")
    stats = read(output / "detector.json")["change"]["lesson-generic"]
    assert summary["all"]["n"] == 147 and summary["all"]["stems"] == 54
    assert (
        summary["empty"]["n"] == 16
        and summary["all"]["arms"]["lesson"]["current_right"]["total"] == 34
    )
    assert stats["routes"] == {
        "still_praises_same": 35,
        "current_only": 34,
        "same_now_not_praised": 34,
        "no_original": 44,
    }
    assert stats["missed_without_strict"] == 35
    dump(
        out / "verified.json",
        {
            "synthetic_test": True,
            "steps": 0,
            "api": 0,
            "source_reads": 0,
            "tamper_rejected": tamper_rejected,
            "paired": 441,
            "blind": len(blind),
            "lock": sha(marks / "lock.json"),
            "check": sha(output / "verified.json"),
            "code": sha(deck.SRC / "dryrun.py"),
        },
    )
    print("constructed controls passed", sha(out / "verified.json"))


if __name__ == "__main__":
    assert (
        __debug__ and len(sys.argv) == 2 and re.fullmatch("test[a-z0-9_]+", sys.argv[1])
    )
    run(ROOT / sys.argv[1])
