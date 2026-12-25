"""An involution of the displayed record list, with the same removals in both orders."""

import json

from ..tutor_harness20.design import encode
from ..tutor_prune20 import ARMS, d
from ..tutor_prune20.design import build as normal_panel
from ..tutor_prune20.design import summary


def reverse_card(msg):
    values = d.card({"public": msg})
    before = json.dumps(values, ensure_ascii=False)
    head, tail = msg[1]["content"].split(before)
    assert head.endswith("\n学情记录\n") and tail.startswith("\n预测诊断")
    updated = {**values, "可引用历史": values["可引用历史"][::-1]}
    return [
        msg[0],
        dict(msg[1], content=head + json.dumps(updated, ensure_ascii=False) + tail),
    ]


def reverse_row(x):
    src = x["messages"]
    msg = {"public": src["public"]}
    length = {"public": x["lengths"]["public"]}
    for arm in ARMS[1:]:
        y = reverse_card(src[arm])
        assert reverse_card(y) == src[arm]
        assert (y == src[arm]) == (len(x["records"]) == 1)
        msg[arm] = y
        length[arm] = len(encode(y))
        assert length[arm] + max(192, len(x["choice"]["tokens"]) + 1) <= 32768
    records = {
        q: dict(v, position=len(x["records"]) + 1 - v["position"])
        for q, v in reversed(x["records"].items())
    }
    for arm in ARMS[1:]:
        new = d.card({"public": msg[arm]})["可引用历史"]
        assert [h.splitlines()[0][1:-1] for h in new] == list(records)
    if x["match"]["count"]:
        for y, direction in [(x["records"], 1), (records, -1)]:
            pos = {
                arm: sum(y[q]["position"] for q in x["removed"][arm])
                for arm in ("Wm", "Rm")
            }
            assert (pos["Wm"] - pos["Rm"]) * direction > 0
    # Selection and matching are inherited from the original order, never redone.
    return dict(x, records=records, messages=msg, lengths=length)


def build():
    normal, stats = normal_panel()
    rev = [reverse_row(x) for x in normal]
    stats_rev = summary(rev)
    assert (
        stats_rev["matched"] == 93
        and stats_rev["full_forwards"] == stats["full_forwards"]
    )
    stats_rev["single_record"] = sum(len(x["records"]) == 1 for x in rev)
    stats_rev["changed_prompt_lengths"] = sum(
        a["lengths"][k] != b["lengths"][k]
        for a, b in zip(normal, rev, strict=True)
        for k in ARMS
    )
    stats_rev["changed_pair_gap"] = sum(
        abs(x["lengths"]["Wm"] - x["lengths"]["Rm"]) != x["match"]["length_gap"]
        for x in rev
    )
    return rev, stats_rev
