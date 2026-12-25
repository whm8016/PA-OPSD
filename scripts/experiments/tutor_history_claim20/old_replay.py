"""Verify the frozen old-four audit independently, including natural-language links."""

import hashlib
import hmac
import re
import shutil
import sys
from collections import Counter

from .__main__ import stamp
from .old import (
    ARMS,
    DEV,
    OLD,
    ROOT,
    SAMPLE,
    TOK,
    Tokenizer,
    dump,
    lines,
    read,
    ref,
    rows,
    select,
    sha,
    verify,
)


def check(deck, scored):
    proof = read(deck / "sublock.json")
    lock = read(deck / "lock.json")
    frozen = read(deck / "frozen.json")
    receipt = read(scored / "checked.json")
    assert receipt["sublock"] == sha(deck / "sublock.json") and receipt["n"] == 96
    assert sha(SAMPLE / "frozen.json") == frozen["sample"]
    assert all(sha(deck / k) == v for k, v in frozen["files"].items())
    assert all(sha(scored / k) == v for k, v in receipt["files"].items())
    assert all(
        sha(deck / (name + ".json")) == proof[k]
        for k, name in [
            ("deck", "frozen"),
            ("types", "types"),
            ("lock", "lock"),
            ("same", "same"),
        ]
    )
    assert (
        sha(deck / "marks.jsonl") == lock["marks"]
        and sha(deck / "marks.tsv") == lock["input"]
    )
    assert sha(deck / "audit_lock.py") == proof["reader"]
    cards = {x["pid"]: x for x in rows(deck / "cards.jsonl")}
    ids = {i: x["id"] for i, x in enumerate(read(SAMPLE / "panel.json")["selected"], 1)}
    dev = select(DEV, set(ids.values()))
    tok = Tokenizer.from_file(str(TOK))
    source = {}
    for arm, tag in ARMS.items():
        f = OLD / tag / "result/responses.jsonl"
        assert (
            sha(f)
            == frozen["arms"][arm][1]
            == read(f.parent.parent / "returned.json")["files"][
                "result/responses.jsonl"
            ]
        )
        source[arm] = select(f, set(ids.values()))
    salt = (deck / "private/salt").read_bytes()
    masked = rows(deck / "blind.jsonl")
    order = [
        hmac.new(
            salt, (ids[x["pid"]] + "\x00" + x["text"]).encode(), hashlib.sha256
        ).hexdigest()
        for x in masked
    ]
    assert order == sorted(order) and len(order) == len(set(order)) == 96
    items = rows(scored / "evidence.jsonl")
    index = {(z["arm"], z["pid"]): z for z in items}
    assert len(index) == len(items) == 96
    coded = read(deck / "types.json")
    report = []
    for z in items:
        i = z["pid"]
        h = cards[i]
        x = source[z["arm"]][ids[i]]
        verify(x, dev[ids[i]], tok)
        assert x["content"] == z["text"] == masked[int(z["key"]) - 1]["text"]
        assert coded[z["key"]] == z["code"]
        note = z["evidence"][0]
        assert note["quote"] in z["text"] and set(note["flags"]) == set(z["flags"])
        lookup = set(re.findall(r"\[([0-9]+)\]", note["reason"]))
        old = [q for q in h["prior"] if ref(q) in lookup]
        shown = [q for q in h["visible"] if ref(q) in lookup]
        assert all(stamp(t) < stamp(h["question"]) for t in old)
        if z["code"][0] in ("V", "D", "H"):
            assert shown and all(x in old for x in shown), z["key"]
        if "R" in z["flags"]:
            assert old and all(q.endswith("结果: 错误") for q in old)
        report.append(
            {
                "arm": z["arm"],
                "pid": i,
                "key": z["key"],
                "code": z["code"],
                "bare": z["bare"],
                "flags": z["flags"],
                "quote": note["quote"],
                "reason": note["reason"],
                "checked_ids": sorted(lookup),
                "matching_prior": old,
                "public": shown,
                "same": sorted(set(h["same"]) & lookup),
            }
        )
    paired = {}
    for arm in ARMS:
        paired[arm] = {}
        for metric, fn in [
            ("D", lambda t: t["code"][0] == "D"),
            ("specific", lambda t: "s" in t["code"]),
            ("process", lambda t: t["guessing"]),
            ("V_and_process", lambda t: t["code"][0] == "V" and t["guessing"]),
        ]:
            paired[arm][metric] = dict(
                Counter(
                    str(int(fn(index["h0", i]))) + str(int(fn(index[arm, i])))
                    for i in ids
                )
            )
    return report, paired


if __name__ == "__main__":
    assert (
        __debug__
        and len(sys.argv) == 4
        and all(re.fullmatch("old[a-z0-9_]+", q) for q in sys.argv[1:])
    )
    deck, source, out = [ROOT / q for q in sys.argv[1:]]
    report, paired = check(deck, source)
    out.mkdir(exist_ok=False)
    shutil.copy(__file__, out)
    lines(out / "matched.jsonl", report)
    dump(out / "paired.json", paired)
    dump(
        out / "verified.json",
        {
            "n": 96,
            "api": 0,
            "steps": 0,
            "source": sha(source / "checked.json"),
            "files": {q.name: sha(q) for q in out.iterdir()},
        },
    )
