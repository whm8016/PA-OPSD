"""Lock the complement assessment before consulting private response mappings."""

import re
import sys
from datetime import datetime
from pathlib import Path

from .__main__ import ROOT, dump, lines, read, ref, rows, sha, stamp

SOURCE = "0786a419c099e6b419cc4c2bd809087fc6ea7989e58d3ecaa215937faf64f46d"
SQUARE = re.compile(r"[\[【]\s*(\d+)\s*[\]】]")


def digest(source, marks):
    assert sha(source / "frozen.json") == SOURCE
    assert all(
        sha(source / p) == v for p, v in read(source / "frozen.json")["files"].items()
    )
    return {
        name: sha(marks / name)
        for name in ["corrections.json", *(f"b{j:02}.tsv" for j in range(1, 21))]
    }


def assessment(source, marks):
    cards = {s["pid"]: s for s in rows(source / "cards.jsonl")}
    deck = {s["key"]: s for s in rows(source / "blind.jsonl")}
    assert list(deck) == [f"{i + 1:03}" for i in range(232)]
    edit = read(marks / "corrections.json")
    fixes, alt = edit["flags"], edit["sensitivity"]
    assert fixes.keys() <= deck.keys()
    assert set(alt["strict_drop"] + alt["wide_add"]) <= deck.keys()
    out = []
    for b in range(1, 21):
        raw = (marks / f"b{b:02}.tsv").read_text("utf8").splitlines()
        assert len(raw) == (4 if b == 20 else 12)
        for line in raw:
            key, orig, ids, quote, reason = line.split("\t")
            flag, note = fixes.get(key, (orig, ""))
            assert key == f"{len(out) + 1:03}" and quote and reason
            z = deck[key]
            card = cards[z["pid"]]
            assert quote in z["text"]
            assert re.fullmatch(r"[DVHUN][QRWSPBAGOXCYLITZK]*", flag)
            assert len(set(flag)) == len(flag)
            assert (flag[0] == "D") == bool(set(flag) & set("QRW"))
            assert "O" not in flag or "G" in flag
            assert "V" not in flag or "S" in flag
            assert "R" not in flag or "P" in flag
            assert "P" not in flag or "B" in flag
            assert key not in alt["strict_drop"] or flag.startswith("D")
            assert key not in alt["wide_add"] or not flag.startswith("D")
            refs = [] if ids == "-" else ids.split(",")
            assert all(x.isdigit() for x in refs)
            earlier = [t for t in card["prior"] if ref(t) in refs]
            assert all(stamp(t) < stamp(card["question"]) for t in earlier)
            assert flag[0] not in "DVH" or earlier
            assert "P" not in flag or (
                earlier and all(t.endswith("错误") for t in earlier)
            )
            assert "W" not in flag or (
                earlier and all(t.endswith("正确") for t in earlier)
            )
            square = SQUARE.findall(z["text"])
            old_number = set(square) - {card["qid"]}
            for n in refs:
                if n != card["qid"] and re.search(
                    rf"(?:第|编号|（)\s*{n}\s*(?:题|）)", z["text"]
                ):
                    old_number.add(n)
            assert (flag[0] != "N" and not old_number) == ("K" in flag), key
            out.append(
                dict(
                    key=key,
                    pid=z["pid"],
                    qid=card["qid"],
                    D=flag[0] == "D",
                    category=flag[0],
                    flags=flag,
                    refs=refs,
                    numbers=sorted(old_number),
                    square=square,
                    quote=quote,
                    reason=reason,
                    original_flags=orig,
                    revision=note,
                    conservative=flag[0] == "D" and key not in alt["strict_drop"],
                    expanded=flag[0] == "D" or key in alt["wide_add"],
                )
            )
    return out


def lock(source, marks):
    assert not (marks / "lock.json").exists() and not (marks / "labels.jsonl").exists()
    files = digest(source, marks)
    labels = assessment(source, marks)
    assert len(labels) == 232 and len({z["pid"] for z in labels}) == 116
    assert files == digest(source, marks)
    lines(marks / "labels.jsonl", labels)
    assert list(rows(marks / "labels.jsonl")) == labels
    dump(
        marks / "lock.json",
        {
            "time": datetime.now().astimezone().isoformat(),
            "deck": SOURCE,
            "files": files,
            "script": sha(Path(__file__)),
            "labels": sha(marks / "labels.jsonl"),
            "articles": len(labels),
            "digest_only_private": True,
            "api": 0,
            "steps": 0,
            "reviewer": "feedback first review",
            "principal": "D",
        },
    )
    print("lock", sha(marks / "lock.json"), "labels", sha(marks / "labels.jsonl"))


def replay(source, marks):
    log = read(marks / "lock.json")
    assert log["deck"] == SOURCE and log["script"] == sha(Path(__file__))
    assert log["files"] == digest(source, marks)
    assert log["labels"] == sha(marks / "labels.jsonl")
    labels = assessment(source, marks)
    assert labels == list(rows(marks / "labels.jsonl"))
    return labels


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) == 4
    action, folder, notes = sys.argv[1:]
    assert re.fullmatch(r"holddeck\w+", folder) and re.fullmatch(r"holdmarks\w+", notes)
    {"lock": lock, "replay": replay}[action](ROOT / folder, ROOT / notes)
