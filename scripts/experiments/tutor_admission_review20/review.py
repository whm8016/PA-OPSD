"""Offset-preserving blind judgements. Mapping is never needed for this step."""

import re
from datetime import datetime

from ..tutor_admission20.panel import header
from . import SRC, dump, lines, read, rows, sha
from .deck import BATCH, SPEC, anchors, check_spec, snapshot

TYPES = re.compile(r"[TPFMHZ][SUQGACYXLJ]*")


def blind_rows(deck):
    check_spec()
    m = read(deck / "frozen.json")
    assert m["spec"] == SPEC and m["n"] == 147 and m["paired"] == 441
    assert snapshot(deck) == m["files"]
    for name in ("deck.py", "review.py", "compare.py"):
        assert sha(SRC / name) == m["files"][name]
    cards = {x["pid"]: x for x in rows(deck / "cards.jsonl")}
    blind = rows(deck / "blind.jsonl")
    assert len(blind) == m["unique"] and len(cards) == 147
    return m, cards, blind


def parse(z, card, notes):
    assert z["pid"] == card["pid"] and z["anchors"] == anchors(z["text"])
    entry = {a["loc"]: a for a in z["anchors"]}
    hit = set()
    previous = {}
    for w in card["prior"]:
        row = header(w)
        assert row["t"] < card["time"]
        previous.setdefault(row["q"], set()).add(row["result"])
    claims = []
    for fields in notes:
        key, loc, kind, qid, quote, why = fields
        assert (
            key == z["key"]
            and why
            and TYPES.fullmatch(kind)
            and len(kind) == len(set(kind))
        ), fields
        quote = quote.replace(r"\n", "\n")
        if not z["text"].strip():
            assert kind == "Z" and quote == "∅" and loc == "-"
        else:
            assert quote and quote in z["text"], (key, quote)
        current = card["qid"]
        q = current if qid == "@" else qid
        assert q in {"?", "-"} or q.isdigit(), fields
        offset = None
        if loc.isdigit():
            a = entry[int(loc)]
            offset = a["start"]
            hit.add(int(loc))
            assert any(
                m.start() <= offset and m.start() + len(quote) >= a["end"]
                for m in re.finditer(r"(?=" + re.escape(quote) + r")", z["text"])
            ), (key, loc, quote)
            assert q == a["q"] or (q == "-" and kind == "Z"), fields
            syntax = a["kind"]
        elif loc == "+":
            assert q.isdigit() and re.search(r"(?<!\d)" + q + r"(?!\d)", quote)
            syntax = "extra"
        else:
            assert loc == "-"
            syntax = "natural"
        if kind[0] == "Z":
            assert kind == "Z"
        else:
            assert q != "-"
        if q == "?":
            assert "L" in kind
        assert "J" not in kind or q == current
        assert "C" not in kind or "G" in kind
        assert "X" not in kind or "G" in kind
        assert "U" not in kind or (
            q in card["status"] and "S" in kind and not set("LQ") & set(kind)
        ), fields
        results = previous.get(q, set())
        history = (
            "mixed"
            if len(results) > 1
            else next(iter(results))
            if results
            else "same_time_only"
            if q in card["same"]
            else "absent"
        )
        claims.append(
            {
                "loc": loc,
                "offset": offset,
                "syntax": syntax,
                "kind": kind,
                "qid": q,
                "current": q == current,
                "card": card["status"].get(q, "outside"),
                "history": history,
                "quote": quote,
                "why": why,
            }
        )
    assert hit == set(entry) and claims, (z["key"], hit, set(entry))
    return {"key": z["key"], "pid": z["pid"], "claims": claims}


def review(deck, marks):
    m, cards, blind = blind_rows(deck)
    adjudicated = []
    batches = {}
    for b in range(1, m["batches"] + 1):
        batch = blind[(b - 1) * BATCH : b * BATCH]
        p = marks / f"b{b:02}.tsv"
        batches[p.name] = sha(p)
        by_key = {}
        for v in p.read_text("utf8").splitlines():
            fields = v.split("\t")
            assert len(fields) == 6, fields
            by_key.setdefault(fields[0], []).append(fields)
        assert list(by_key) == [z["key"] for z in batch], p.name
        for z in batch:
            adjudicated.append(parse(z, cards[z["pid"]], by_key[z["key"]]))
    assert len(adjudicated) == m["unique"]
    return adjudicated, batches


def lock(deck, marks):
    assert not (marks / "lock.json").exists() and not (marks / "labels.jsonl").exists()
    adjudicated, files = review(deck, marks)
    lines(marks / "labels.jsonl", adjudicated)
    assert rows(marks / "labels.jsonl") == adjudicated
    dump(
        marks / "lock.json",
        {
            "deck": sha(deck / "frozen.json"),
            "files": files,
            "labels": sha(marks / "labels.jsonl"),
            "articles": len(adjudicated),
            "time": datetime.now().astimezone().isoformat(),
            "steps": 0,
            "api": 0,
        },
    )
    print("label lock", sha(marks / "lock.json"))


def replay(deck, marks):
    m = read(marks / "lock.json")
    assert m["deck"] == sha(deck / "frozen.json") and m["labels"] == sha(
        marks / "labels.jsonl"
    )
    adjudicated, files = review(deck, marks)
    assert files == m["files"] and adjudicated == rows(marks / "labels.jsonl")
    return {x["key"]: x for x in adjudicated}
