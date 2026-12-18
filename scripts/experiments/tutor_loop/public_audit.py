"""Descriptive bracket checks on original LongTutor feedback. No proxy is an official score."""

from collections import Counter
import sys, re
from pathlib import Path
from . import task as t
from .prepare import prior, rows, write
from .metrics import pair


def analyze(root):
    p = root / "panel01"
    t.load(p)
    dev = t.read(p / "dev.json")
    groups = {
        "parent": prior / "neutral420",
        "skill": root / "skill",
        "sft_control": root / "sft_control",
    }
    cache = {tag: rows(d / "generate/responses.jsonl") for tag, d in groups.items()}
    out = []
    summary = {}
    flags = {}
    for i, x in enumerate(dev):
        entry = dict(
            id=x["uid"], current=x["k"], eligible=sorted(t.truth(x)), history=x["h"]
        )
        for tag, a in cache.items():
            s = a[i]["content"]
            assert (
                x["uid"] == a[i]["id"]
                and a[i]["prompt"] == cache["parent"][i]["prompt"]
            )
            refs = set(re.findall(r"\[(\d+)\]", s)) - {x["k"]}
            visible = {j for j, y, _ in x["h"]}
            success = {j for j, y, _ in x["h"] if y}
            entry[tag] = dict(
                text=s,
                ids=sorted(refs),
                mention=bool(refs),
                out=bool(refs - visible),
                wrong_only=bool(refs & (visible - success)),
                valid=bool(refs & t.truth(x)),
                other=bool(refs - t.truth(x)),
                ask=bool(re.search(r"[？?]", s)),
                empty=not s.strip(),
                assertive_history=bool(
                    re.search("你之前|你刚才|你上次|还记得|做过", s)
                ),
            )
        out.append(entry)
    for tag in cache:
        group = {}
        for k, ls in [
            ("all", out),
            ("eligible", [x for x in out if x["eligible"]]),
            ("no_eligible", [x for x in out if not x["eligible"]]),
            ("empty_history", [x for x in out if not x["history"]]),
        ]:
            group[k] = dict(
                n=len(ls),
                **{
                    f: sum(x[tag][f] for x in ls)
                    for f in [
                        "mention",
                        "out",
                        "wrong_only",
                        "valid",
                        "other",
                        "ask",
                        "empty",
                        "assertive_history",
                    ]
                },
            )
        summary[tag] = group
        print(tag, group["all"])
    write(root / "public_checks.json", summary)
    write(root / "public_pairs.json", out)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
