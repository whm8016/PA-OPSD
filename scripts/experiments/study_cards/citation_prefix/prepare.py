"""Build branch labels from public training cards only and replay known trajectories."""

from pathlib import Path
import sys, json
from collections import Counter
from ..evidence_choice.exposure import (
    RAW,
    BASE,
    OLD,
    TOK,
    parse,
    unpack,
    read,
    sha,
    write,
    fields,
    Tokenizer,
)
from ..lesson_rank.pack import REP
from .branch import locate, digits


def candidates(row, public):
    cur, h = unpack(row)
    head, card, _ = fields(public[1]["content"])
    assert head == "当前题\n" + cur + "\n"
    q = parse(cur)
    freq = Counter(parse(t)["qid"] for t in h)
    choices = {}
    for r in card["可引用历史"]:
        v = parse(r)
        if r not in h or v["date"] >= q["date"]:
            raise ValueError("unverified card")
        if v["qid"] == q["qid"] or freq[v["qid"]] != 1:
            continue
        if set(v["concepts"]) & set(q["concepts"]) and v["result"] in ("正确", "错误"):
            choices[v["qid"]] = int(v["result"] == "正确")
    return choices


def run(out):
    assert __debug__
    out.mkdir()
    tok = Tokenizer.from_file(str(TOK))
    table = digits(lambda s: tok.encode(s, add_special_tokens=False).ids)
    train = OLD / "panel01/train.jsonl"
    panel = read(train)
    raw = {r["sample_id"]: r for r in read(RAW)}
    assert len(panel) == len(raw) == 420
    rows = []
    for x in panel:
        c = candidates(raw[x["id"]], x["public"])
        assert all(
            tok.encode(v, add_special_tokens=False).ids == [table[d] for d in v]
            for v in c
        )
        rows.append(dict(id=x["id"], choices=c))
    write(out / "choices.jsonl", rows)
    result = dict(
        n=len(rows),
        mixed=sum(set(r["choices"].values()) == {0, 1} for r in rows),
        seeds={},
        inputs={
            str(f): sha(f)
            for f in [
                RAW,
                train,
                TOK,
                out / "choices.jsonl",
                Path(__file__),
                Path(__file__).with_name("branch.py"),
            ]
        },
    )
    for seed, src in [(42, BASE), (314, REP / "joint314"), (2718, REP / "joint2718")]:
        f = src / "rollouts.jsonl"
        group = {z["id"]: z for z in read(f)}
        assert len(group) == 420
        slots = []
        for i, r in enumerate(rows, 1):
            t = group[r["id"]]
            s = t["tokens"]
            rec = locate(s, tok.decode, table, r["choices"])
            if rec is None:
                continue
            k = rec["k"]
            assert locate(s[:k] + [-1], tok.decode, table, r["choices"]) == rec
            assert tok.decode(s[:k]) == rec["lexical"] + rec["prefix"]
            assert t["kl_gradient"][k] > 0
            chosen = (
                "right"
                if s[k] in rec["pos"]
                else "wrong"
                if s[k] in rec["neg"]
                else "other"
            )
            slots.append(
                dict(
                    i=i,
                    id=r["id"],
                    **rec,
                    chosen=chosen,
                    kl=t["kl_gradient"][k],
                    raw=s[k],
                )
            )
        write(out / f"seed{seed}.jsonl", slots)
        record = dict(
            n=len(slots),
            first=[r["i"] for r in slots if r["i"] <= 4],
            choices=Counter(r["chosen"] for r in slots),
            depth=Counter(len(r["prefix"]) for r in slots),
            source=sha(f),
        )
        print(seed, record)
        result["seeds"][seed] = record
    print("mixed", result["mixed"])
    (out / "manifest.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), "utf8"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
