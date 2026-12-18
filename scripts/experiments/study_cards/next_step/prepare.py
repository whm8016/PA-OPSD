"""Build verified auxiliary actions for training only. Never package numeric witnesses."""

import json
import re
import sys
from itertools import permutations
from pathlib import Path

from tokenizers import Tokenizer

from ..citation_alias.prepare import TOK
from ..lesson_rank.pack import OLD, ROOT, extract, load, read, sha, write
from ..math_content.source_check import calc


def validate(k, expr, row):
    v = [calc(x) for x in expr.split(",")]
    assert all(x.denominator == 1 for x in v)
    got = list(map(int, v))
    ans = [row["options"].get(x, x).replace("$$", "") for x in row["answer"]]
    if k == "756":
        assert ans == ["薇儿"] and got == [8, 10] and got[0] < got[1]
    elif k == "3582":
        assert ans == [r"速度\times 时间=路程"] and got == [8100000]
    elif k == "3645":
        assert ans == ["九"] and got == [9]
    elif k in ("1109", "1125"):
        assert got == list(map(int, re.findall(r"\d+", ans[0])))
    else:
        assert v == [
            calc(
                t.replace(r"\div", "/")
                .replace(r"\times", "*")
                .replace("（", "(")
                .replace("）", ")")
                .strip()
            )
            for t in ans
        ]
    if k == "191":
        assert got == [sum(x % 5 == 0 for x in (152, 430, 375, 504, 2125))]
    if k == "202":
        assert got == [
            sum(x % 8 == 0 for x in (6741, 5232, 5868, 585, 7579, 2992, 2009))
        ]
    if k == "1840":
        assert got == [
            sorted(
                int("".join(t))
                for t in permutations("01479", 4)
                if t[0] != "0" and int("".join(t)) % 3 == 0
            )[4]
        ]
    if k == "4891":
        assert got == [a for a in range(10) if int(f"274{a}815") % 11 == 0]
    if k in ("5052", "5105"):
        assert got == [n for n in range(1, 10) if 35 % n == 5]
    if k == "3817":
        assert got[1] - got[2] == 14 and got[1] - got[2] // 10 == 122
    if k == "2524":
        assert ((got[0] - 2) // 2 + 2) * 2 == 2014
    if k == "1094":
        assert got[0] - 4 * 2 == -2
    if k == "2288":
        assert divmod(got[0], 2019 - got[0]) == (49, 19)
    if k == "1120":
        assert sum(got[1:3]) + got[0] == 415 and divmod(
            got[-1], got[0] - got[-1]
        ) == tuple(got[1:3])
    return got


def run(out):
    out.mkdir()
    src = ROOT / "math_content_20261216_r1/source03/questions.jsonl"
    bank = {r["qid"]: r for r in read(src)}
    file = Path(__file__).with_name("actions.tsv")
    gold = OLD / "panel01/train.jsonl"
    assert sha(gold) == load(OLD / "bundle.json")["train"]
    tr = read(gold)
    tok = Tokenizer.from_file(str(TOK))
    ids = lambda t: tok.encode(t, add_special_tokens=False).ids
    items = {}
    for line in file.read_text("utf8").splitlines():
        k, expr, t = line.split("\t")
        assert (
            k not in items
            and "image_" not in bank[k]["content"]
            and "[" not in t
            and t.endswith(("？", "。"))
        )
        result = validate(k, expr, bank[k])
        items[k] = {
            "qid": k,
            "expression": expr,
            "witness": result,
            "question": bank[k]["content"],
            "action": t,
        }
    assert len(items) == 72
    write(out / "witnesses.jsonl", items.values())
    rows = []
    for i, r in enumerate(tr):
        k = extract(r["public"])[0]
        assert (
            i + 1 in bank[k]["indices"]
            and bank[k]["content"].strip()
            in r["public"][1]["content"].split("学情记录\n")[0]
        )
        p = t = ""
        if k in items:
            p = [
                "咱们一步一步来。\n",
                "我们先来看题目里的条件。\n",
                "先别急着算，想一想。\n",
                "咱们把这道题拆开看。\n",
            ][i % 4]
            t = items[k]["action"]
            assert ids(p + t) == ids(p) + ids(t) and 10 < len(ids(t)) < 150
        rows.append({"id": r["id"], "prefix": p, "action": t})
    write(out / "actions.jsonl", rows)
    dev = read(OLD / "panel01/inputs/dev.jsonl")
    assert not {r["id"] for r in tr} & {r["id"] for r in dev}
    train_q = {extract(r["public"])[0] for r in tr}
    dev_q = {extract(r["public"])[0] for r in dev}
    assert len(train_q) == 112 and len(dev_q) == 92 and not train_q.intersection(dev_q)
    report = {
        "active": sum(bool(r["action"]) for r in rows),
        "first": [bool(r["action"]) for r in rows[:4]],
        "tokens": sum(len(ids(r["action"])) + 1 for r in rows if r["action"]),
        "questions": len(items),
        "hashes": {
            str(p): sha(p)
            for p in [
                gold,
                src,
                file,
                TOK,
                out / "actions.jsonl",
                Path(__file__),
                out / "witnesses.jsonl",
            ]
        },
    }
    print({k: v for k, v in report.items() if k != "hashes"})
    (out / "ok.json").write_text(json.dumps(report, indent=2), "utf8")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
