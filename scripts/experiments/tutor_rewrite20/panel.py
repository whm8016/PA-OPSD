"""Build exact retained-token prefixes. No gold labels or original continuation on device."""

import re
from . import C, DK, DRAFT, FIT, NOTES, PINS, rows, sha
from ..tutor_critic20.panel import bind as match
from ..tutor_feedback20.qualify import review_prompt
from ..tutor_evolve20.lesson import engine, prompt
from .gpu import ARMS

# Explicitly stated values include wrong values. Implicit partial answers are
# excluded jointly in the exposure sensitivity, alongside explicit final answers.
EXPOSED = {
    "own": {
        7: "正确减数是10倍",
        13: "减数118与被减数1180",
        18: "等边三角形",
        20: "AE=4",
        31: "代入得12",
        40: "原多12个",
        66: "引文4，意见6",
        67: "a=0或11",
        74: "C 商4余30",
        102: "C 商4余30",
    },
    "dk": {
        13: "减数120与被减数134",
        14: "菱形面积9",
        39: "AE=4",
        51: "多16厘米",
        55: "a=0",
        56: "3人",
        74: "商4余30",
        98: "仅B错误",
        117: "AE=4",
        124: "最小为79",
    },
    "clue": {},
}
PARTIAL = {
    "own": {50: "5+1份暗示5倍"},
    "dk": {50: "5份是被除数，1份是除数"},
    "clue": {7: "x/10给出10倍关系", 50: "1份与5份给出第一空", 74: "商4", 98: "排除C"},
}
OTHER = {
    59: "给出未求值的AF算式",
    90: "分糖上界8恰与分法数相同",
    120: "两种保留法，双方对整数部分的意见均有冲突",
}


def cut(y, d):
    a = y["anchor"]
    tokens = d["tokens"]
    text = d["content"]
    tok = engine()
    assert tok.decode(tokens, skip_special_tokens=True) == text
    assert tokens[a["begin"] : a["end"]] == a["ids"] and text[a["offset"]] == a["char"]
    starts = [
        j
        for j in range(a["offset"] + 1)
        if text.startswith(a["phrase"], j) and a["offset"] < j + len(a["phrase"])
    ]
    assert len(starts) == 1
    edges = {m.end() for m in re.finditer(r"[。？！!?\n]", text[: starts[0]])}
    for k in range(a["begin"], 0, -1):
        retained = tok.decode(tokens[:k], skip_special_tokens=False)
        if len(retained) in edges and text.startswith(retained):
            assert len(retained) <= starts[0] and k < 192
            return k, retained, starts[0]
    raise AssertionError("No exact pre-clause boundary")


def bind():
    assert all(sha(p) == h for p, h in PINS.items())
    data = match()
    cases = []
    jobs = []
    for x, f, d, y, own, dk in zip(
        data,
        *map(
            rows,
            [
                FIT,
                DRAFT,
                NOTES,
                C / "result/reviews.jsonl",
                DK / "feedback_source.jsonl",
            ],
        ),
        strict=True,
    ):
        if y["label"] != "wrong":
            continue
        i = y["index"]
        assert y["id"] == d["id"] == f["id"] == x["id"] == dk["id"] == own["id"]
        k, head, start = cut(y, d)
        comments = dict(
            public="",
            generic=x["comment"]["generic"],
            own=own["text"] if x["own"] else x["comment"]["generic"],
            dk=dk["text"] if x["dk"] else x["comment"]["generic"],
            clue=x["comment"]["clue"],
        )
        assert tuple(comments) == ARMS
        chats = {
            arm: review_prompt(f["public"], c) if c else f["public"]
            for arm, c in comments.items()
        }
        prompts = {arm: prompt(c) for arm, c in chats.items()}
        assert prompts["public"] == d["prompt"] and len(prompts["generic"]) == len(
            prompts["clue"]
        )
        assert all((prompts[k] != prompts["generic"]) == x[k] for k in ("own", "dk"))
        for arm, chat in chats.items():
            assert chat[0] == f["public"][0] and chat[1]["content"].startswith(
                f["public"][1]["content"]
            )
            assert chat[1]["content"].endswith(comments[arm])
        pos = len(jobs)
        job = dict(
            i=pos,
            id=f["id"],
            batch=pos // 12,
            chats=chats,
            prompts=prompts,
            prefix=d["tokens"][:k],
        )
        jobs.append(job)
        for tab in (EXPOSED, PARTIAL):
            for a in ("own", "dk"):
                if i in tab[a]:
                    assert x[a]
        exposed = {a: v[i] for a, v in EXPOSED.items() if i in v}
        partial = {a: v[i] for a, v in PARTIAL.items() if i in v}
        cases.append(
            dict(
                i=pos,
                id=f["id"],
                original_i=i,
                qid=y["q"],
                cluster=y["cluster"],
                question=f["public"][1]["content"].split("知识点")[0].strip(),
                image=y["image"],
                retained=head,
                cut=k,
                remaining=192 - k,
                start=start,
                anchor=y["anchor"],
                evidence=y["evidence"],
                old=d["content"],
                old_tokens=d["tokens"],
                own=x["own"],
                dk=x["dk"],
                comments=comments,
                exposed=exposed,
                partial=partial,
                other=OTHER.get(i, ""),
                clean=not (exposed or partial),
            )
        )
    for pos in range(0, len(jobs), 12):
        batch = jobs[pos : pos + 12]
        width = max(
            len(p) + len(j["prefix"]) for j in batch for p in j["prompts"].values()
        )
        assert width + max(192 - len(j["prefix"]) for j in batch) <= 32768
        for j in batch:
            j["width"] = width
    assert (
        len(jobs) == 37
        and len({x["qid"] for x in cases}) == 26
        and len({x["id"] for x in cases}) == 37
    )
    assert (
        sum(x["own"] for x in cases),
        sum(x["dk"] for x in cases),
        sum(x["clean"] for x in cases),
    ) == (34, 31, 18)
    return cases, jobs
