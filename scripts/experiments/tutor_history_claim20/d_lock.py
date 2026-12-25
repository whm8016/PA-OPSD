"""Lock source-masked claims for D and verify the verbatim evidence."""
import re
import sys
from datetime import datetime
from pathlib import Path

from .__main__ import ROOT, dump, lines, read, ref, rows, sha, stamp
from .d_deal import check
from .hold_lock import SOURCE, SQUARE

FIRST = "bfb73de9a471dc1835a3d4e00be9f4ff9b174ef0d2c91fddd0f15630d48e6b0f"


def parse(source, marks, pin):
    assert sha(source / "frozen.json") == pin
    meta = check(source, True)
    assert meta["pool"] == SOURCE
    assert (pin == FIRST) == (meta["earlier"] is None)
    cards = {x["pid"]: x for x in rows(source / "cards.jsonl")}
    deck = list(rows(source / "blind.jsonl"))
    assert len(deck) == meta["count"] and len(cards) == 116
    edits = read(marks / "corrections.json")
    keys = {z["key"] for z in deck}
    strict = set(edits["sensitivity"]["strict_drop"])
    assert set(edits["flags"]) | strict <= keys
    paths = [marks / f"b{i//12+1:02}.tsv" for i in range(0, len(deck), 12)]
    assert paths == sorted(marks.glob("b*.tsv"))
    hashes = {p.name:sha(p) for p in [*paths, marks/"corrections.json"]}
    labels = []
    for j, p in enumerate(paths):
        block = p.read_text("utf8").splitlines()
        for raw, z in zip(block, deck[12*j:12*j+12], strict=True):
            key, initial, ids, quote, reason = raw.split("\t")
            assert key == z["key"] == f"{len(labels)+1:03}"
            assert (quote and quote in z["text"]) or (not z["text"].strip() and quote == "-")
            assert reason
            f, note = edits["flags"].get(key, [initial, ""])
            assert re.fullmatch(r"[DVHUN][QRWSPBAGOXCYLITZKJ]*",f)
            assert len(f) == len(set(f))
            assert ("D" in f) == bool(set(f) & set("QRW"))
            assert key not in strict or "D" in f
            assert all(a not in f or b in f for a,b in ["OG","CG","VS","QS","RP","PB"])
            c = cards[z["pid"]]
            refs = [] if ids == "-" else ids.split(",")
            assert all(k.isdigit() for k in refs)
            old = {k:[x for x in c["prior"] if ref(x)==k] for k in refs}
            assert all(stamp(x)<stamp(c["question"]) for v in old.values() for x in v)
            assert f[0] not in "DVH" or any(old.values())
            for label, status in [("P","错误"),("R","错误"),("W","正确")]:
                assert label not in f or any(v and all(x.endswith(status) for x in v) for v in old.values()), key
            square = SQUARE.findall(z["text"])
            numbers = set(square)-{c["qid"]}
            numbers.update(k for k in refs if k != c["qid"] and re.search(rf"(?:第|编号|（)\s*{k}\s*(?:题|）)",z["text"]))
            assert numbers <= set(refs), key
            assert (f[0]!="N" and not numbers)==("K" in f), key
            labels.append(dict(key=key, pid=z["pid"], qid=c["qid"], D=f[0]=="D",
                               category=f[0], flags=f, refs=refs, numbers=sorted(numbers),
                               square=square, quote=quote, reason=reason, original_flags=initial,
                               revision=note, conservative=f[0]=="D" and key not in strict))
    assert all(sha(marks/k)==v for k,v in hashes.items())
    return labels, hashes


def lock(source, marks, pin):
    assert not (marks/"lock.json").exists() and not (marks/"labels.jsonl").exists()
    labels, files = parse(source, marks, pin)
    lines(marks/"labels.jsonl", labels)
    dump(marks/"lock.json", dict(time=datetime.now().astimezone().isoformat(), deck=pin, files=files,
         script=sha(Path(__file__)), labels=sha(marks/"labels.jsonl"), articles=len(labels),
         digest_only_private=True, api=0, steps=0, reviewer="feedback", principal="D"))
    assert labels == replay(source, marks)
    print("lock",sha(marks/"lock.json"),"labels",sha(marks/"labels.jsonl"))


def replay(source, marks):
    log = read(marks/"lock.json")
    assert log["script"] == sha(Path(__file__))
    labels, files = parse(source, marks, log["deck"])
    assert files == log["files"] and log["labels"] == sha(marks/"labels.jsonl")
    assert labels == list(rows(marks/"labels.jsonl"))
    return labels


if __name__ == "__main__":
    assert __debug__ and len(sys.argv)==4
    source, marks, pin = sys.argv[1:]
    assert re.fullmatch(r"ddeck\w+",source) and re.fullmatch(r"dmarks\w+",marks)
    lock(ROOT/source, ROOT/marks, pin)
