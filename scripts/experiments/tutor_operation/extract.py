"""Collect standalone two-integer operations in the actual response. Never execute response text."""

from pathlib import Path
from collections import defaultdict, Counter
import re, sys
from ..tutor_peer.policy import ROOT, PACK, read, load, sha, dump, write
from ..study_cards.lesson_rank.pack import extract as identity

EXTERNAL = ROOT / "tutor_peer_20261216_r1/external01"
OPS = {
    "加上": "+",
    "加": "+",
    "减去": "-",
    "减掉": "-",
    "减": "-",
    "乘以": "*",
    "乘": "*",
    "除以": "/",
    "+": "+",
    "-": "-",
    "×": "*",
    "÷": "/",
    "*": "*",
    "/": "/",
    "＋": "+",
    "－": "-",
    "−": "-",
    "✖": "*",
    "\\times": "*",
    "\\div": "/",
}
PAT = re.compile(
    r"(?P<a>[0-9]{1,6})[ \t$]*(?P<op>"
    + "|".join(map(re.escape, OPS))
    + r")[ \t$]*(?P<b>[0-9]{1,6})"
)
MASK = re.compile(r"(?:\[|【)[0-9,，、\s~\-–—]+(?:\]|】)|question_\d+-image_\d+")
PRE = re.compile(
    r"(?:[0-9a-zA-Z.×÷*/+－−\-]|[加减乘除][以上去掉]?|\\times|\\div|[（(])$"
)
POST = re.compile(
    r"^(?:[0-9a-zA-Z×÷*/+－−\-）)]|\.\d|[加减乘除][以上去掉]?\d|\\times|\\div)"
)


def key(a, op, b):
    if op in ("+", "*") and a > b:
        a, b = b, a
    return f"{a}{op}{b}"


def ops(text):
    masked = MASK.sub(lambda m: "_" * len(m[0]), text)
    for m in PAT.finditer(masked):
        a, op, b = int(m["a"]), OPS[m["op"]], int(m["b"])
        before = masked[: m.start()].rstrip(" \t$")
        after = masked[m.end() :].lstrip(" \t$")
        if not after or PRE.search(before) or POST.search(after):
            continue
        if before.endswith(("[", "【", "_")) or after.startswith(("]", "】", "_")):
            continue
        if re.match(
            r"^(?:\\(?:square|blacksquare|Box|triangle)|[□■◇△]|个(?:[0-9]|未知数|除数|被除数)|倍的|[（(][0-9a-zA-Z])",
            after,
        ):
            continue
        if op == "-" and re.match(r"^(?:的)?(?:范围|之间|以内|年级|号题|页)", after):
            continue
        if before.endswith(("□", "■", "◇", "△")):
            continue
        if re.match(r"^=\s*[0-9.]*\s*$", after):
            continue
        if (
            m["a"].startswith("0")
            and len(m["a"]) > 1
            or m["b"].startswith("0")
            and len(m["b"]) > 1
        ):
            continue
        yield dict(
            at=m.start(), end=m.end(), literal=m[0], a=a, b=b, op=op, key=key(a, op, b)
        )


def stem(row):
    s = row["public"][1]["content"].split("知识点:")[0].splitlines()
    return "\n".join(s[2:]).strip().replace("$", "")


def run(out):
    out.mkdir()
    cfg = load(PACK / "manifest.json")
    for k, f in [("train", "train"), ("dev", "public")]:
        assert sha(PACK / (f + ".jsonl")) == cfg[k]
    train = read(PACK / "train.jsonl")
    dev = read(PACK / "public.jsonl")
    assert len(train) == 420 and len(dev) == 140
    assert len({r["id"].split("||")[0] for r in train + dev}) == 560
    allq = {}
    stats = {}
    files = {}
    for tag in ["train", "main", "six", "four"]:
        inputs = train if tag == "train" else dev
        data = inputs if tag == "train" else read(EXTERNAL / (tag + ".jsonl"))
        body = []
        examples = defaultdict(dict)
        hit_people = set()
        eligible = set()
        for i, (r, d) in enumerate(zip(inputs, data, strict=True)):
            assert r["id"] == d["id"]
            q = identity(r["public"])[0]
            if tag != "train":
                assert d["q"] == q
            s = stem(r)
            assert allq.setdefault(q, s) == s
            image = "image_" in s or "如图" in s or "下图" in s
            if not image:
                eligible.add(i)
            for a, v in enumerate(d["texts" if tag == "train" else "text"]):
                marks = [] if image else list(ops(v))
                if marks:
                    hit_people.add(i)
                body.append(dict(i=i, q=q, slot=a, image=image, text=v, marks=marks))
                for m in marks:
                    assert v[m["at"] : m["end"]] == m["literal"]
                    t = examples[q].setdefault(m["key"], [0, ""])
                    t[0] += 1
                    if not t[1]:
                        t[1] = v[max(0, m["at"] - 32) : m["end"] + 34].replace(
                            "\n", " "
                        )
        write(out / (tag + ".jsonl"), body)
        stats[tag] = dict(
            n=len(body),
            people=len(inputs),
            seen=len(eligible),
            hit=len(hit_people),
            q=len(examples),
            total=sum(len(t["marks"]) for t in body),
            replies=sum(bool(t["marks"]) for t in body),
            distinct=sum(map(len, examples.values())),
        )
        files[tag] = sha(out / (tag + ".jsonl"))
        print(tag, stats[tag])
    qs = [{identity(r["public"])[0] for r in subset} for subset in [train, dev]]
    assert qs[0].isdisjoint(qs[1])
    dump(out / "questions.json", allq)
    for name, tags in [("learn", ["train"]), ("audit", ["main", "six", "four"])]:
        cases = defaultdict(Counter)
        excerpt = {}
        for tag in tags:
            for v in read(out / (tag + ".jsonl")):
                q = v["q"]
                t = v["text"]
                for m in v["marks"]:
                    cases[q][m["key"]] += 1
                    excerpt.setdefault(
                        (q, m["key"]),
                        t[max(m["at"] - 38, 0) : m["end"] + 38].replace("\n", " "),
                    )
        lines = [
            dict(q=q, stem=allq[q], key=k, n=c, example=excerpt[q, k])
            for q in sorted(cases, key=int)
            for k, c in cases[q].most_common()
        ]
        write(out / (name + "_blind.jsonl"), lines)
        print(name, len(lines))
    dump(
        out / "manifest.json",
        dict(
            stats=stats,
            files=files,
            script=sha(Path(__file__)),
            inputs=sha(PACK / "manifest.json"),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
