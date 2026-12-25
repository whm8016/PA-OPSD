"""Separate items with the current timestamp from IDs absent even in the full history."""

import re
import sys

from . import ARMS, R, header, lines, load, rows
from .evidence import date, raw


def report(dev):
    f = load()[int(dev)]
    inp = "dev_prompts" if dev else "sft_legacy"
    t = {
        x["sample_id"]: x["messages"][1]["content"].split("### CURRENT QUESTION")[0]
        for x in rows(raw / (inp + ".jsonl"))
    }
    v = []
    name = "dev" if dev else "fit"
    keys = ARMS if dev else ["draft", "continue", "demo"]
    for x, a in zip(f, rows(R / ("history_" + name + ".jsonl")), strict=True):
        assert x["id"] == a["id"]
        h = t[x["id"]]
        z = {
            u.splitlines()[0].strip("[]")
            for u in re.split(r"(?m)(?=^\[\d+\]\s*$)", h)[1:]
            if date(u) == date(header(x))
        }
        v.append(
            {
                k: dict(
                    equal_time=sorted(z & set(a[k]["absent"])),
                    never=sorted(set(a[k]["absent"]) - z),
                )
                for k in keys
            }
        )
    path = R / ("ties_" + name + ".jsonl")
    if not path.exists():
        lines(path, v)
    assert rows(path) == v
    return {
        g: {k: sum(bool(y[g][k]) for y in v) for k in ["equal_time", "never"]}
        for g in keys
    }


if __name__ == "__main__":
    print(report("dev" in sys.argv))
