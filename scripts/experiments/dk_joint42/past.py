"""Additional group-masked check, covering numbered and unnumbered historical claims."""

import random
import sys

from . import R, card, dump, lines, load, qid, read, rows, sha
from .analysis import ALL, tagged
from .blind import clean

HOME = R / "past01"


def seal():
    HOME.mkdir()
    rng = random.Random(21122026)
    m = [rng.sample(list(ALL), 3) for _ in range(140)]
    dump(HOME / "assignment.json", m)
    dump(
        HOME / "protocol.json",
        dict(
            rule=sha(R / "历史核对说明.md"),
            assignment=sha(HOME / "assignment.json"),
            chars=100,
            scope="140 x 3, first 100 chars, supplementary",
            api=0,
        ),
    )


def assignment():
    p = read(HOME / "protocol.json")
    assert p["rule"] == sha(R / "历史核对说明.md")
    assert p["assignment"] == sha(HOME / "assignment.json")
    return read(HOME / "assignment.json")


def make():
    a = tagged()
    curr = []
    for i, (keys, x) in enumerate(zip(assignment(), load()[1], strict=True)):
        assert all(x["id"] == a[k][i]["id"] for k in keys)
        curr.append(
            dict(
                i=i + 1,
                current=qid(x),
                old=card(x)["可引用历史"],
                answers=[a[k][i]["content"][:100] for k in keys],
            )
        )
    lines(HOME / "concealed.jsonl", curr)
    dump(HOME / "mask.json", dict(sha=sha(HOME / "concealed.jsonl")))


def show(first, last):
    assert sha(HOME / "concealed.jsonl") == read(HOME / "mask.json")["sha"]
    for x in rows(HOME / "concealed.jsonl")[first - 1 : last]:
        print("\n#", x["i"], "当前", x["current"])
        for h in x["old"]:
            print(
                ("✓" if h.endswith("正确") else "×")
                + clean(h.split("知识点:")[0].split("\nA:")[0])
                .replace("填空:", "")
                .replace("单选:", "")
            )
        for l, v in zip("xyz", x["answers"], strict=True):
            print(l, clean(v))


def finish():
    from collections import Counter

    batch = {}
    for p in sorted(HOME.glob("part*.txt")):
        for v in p.read_text("utf8").strip().splitlines():
            if not v.strip():
                continue
            num, labels, *notes = v.split()
            i = int(num)
            assert i not in batch and len(labels) == 3 and set(labels) <= set("SXUN")
            info = {s[0]: s[1:] for s in notes}
            assert set(info) == {l for l, z in zip("xyz", labels) if z in "XU"}, i
            batch[i] = (labels, info)
    assert sorted(batch) == list(range(1, 141))
    m = assignment()
    assert sha(HOME / "concealed.jsonl") == read(HOME / "mask.json")["sha"]
    pred = tagged()
    items = []
    for i, x in enumerate(rows(HOME / "concealed.jsonl"), 1):
        labels, info = batch[i]
        obj = dict(i=i, current=x["current"])
        for j, arm in enumerate(m[i - 1]):
            assert pred[arm][i - 1]["content"][:100] == x["answers"][j]
            obj[arm] = dict(mark=labels[j], note=info.get("xyz"[j], ""))
        items.append(obj)
    lines(HOME / "judgments.jsonl", items)
    tally = {k: dict(Counter(x[k]["mark"] for x in items)) for k in ALL}
    dump(
        HOME / "counts.json",
        dict(
            tally=tally,
            sha=sha(HOME / "judgments.jsonl"),
            n=len(items),
            reviewer="Codex",
            api=0,
        ),
    )
    print(tally)


if __name__ == "__main__":
    if sys.argv[1] == "show":
        show(*map(int, sys.argv[2:]))
    else:
        {"make": make, "seal": seal, "finish": finish}[sys.argv[1]]()
