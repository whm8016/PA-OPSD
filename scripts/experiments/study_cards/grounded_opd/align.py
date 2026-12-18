"""Training-only repair of unreachable citations, with independent order treatment."""

import copy
import json
import re

from . import panel


def fields(prompt):
    head, tail = prompt.split("学情记录\n")
    raw, end = tail.split("\n预测诊断：")
    card = json.loads(raw)
    if raw != json.dumps(card, ensure_ascii=False):
        raise ValueError("noncanonical card")
    return head, card, end


def features(record):
    return re.search(r"\n知识点: (.+)\n时间: ", record)[1].split(", ")


def bridge(head, records, good):
    # Prefer a specific common skill. Break ties independently of display order.
    skills = features(head)
    candidates = []
    for r in records:
        q = r.splitlines()[0][1:-1]
        if q not in good or not r.endswith("结果: 正确"):
            continue
        shared = [s for s in skills if s in features(r)]
        if shared:
            candidates.append((skills.index(shared[-1]), len(shared), q, shared[-1]))
    if candidates:
        _, _, q, skill = max(candidates)
        return (
            f"你做对过[{q}]，两道题都涉及“{skill}”。",
            f"还记得你答对的[{q}]吗？这道题也要用到“{skill}”。",
            f"想一想你做对的[{q}]，它和这题的共同点是“{skill}”。",
            f"小同学，咱们再看看“{skill}”。你之前做对的[{q}]也考到了它。",
        )[int(head.splitlines()[1][1:-1]) % 4]
    return ""


def make(gold, notes, arm):
    if arm not in ("repair", "paired"):
        raise ValueError(arm)
    x = panel.make(gold, notes)
    head, card, _ = fields(x["public"][1]["content"])
    records = card["可引用历史"]
    if x["spans"]:
        parts, last = [], 0
        for start, stop in x["spans"]:
            phrase = x["content"][start:stop]
            number = re.match(r"^\s*(\d+[.、]\s*)", phrase)
            parts.append(x["content"][last:start] + (number[1] if number else ""))
            last = stop
        parts.append(x["content"][last:])
        rest = "".join(parts).strip()
        qid = head.splitlines()[1][1:-1]
        if set(panel.BRACKET.findall(rest)) - {qid} - set(x["good"]):
            raise ValueError("unsupported citation")
        intro = (
            ""
            if set(panel.BRACKET.findall(rest)) - {qid}
            else bridge(head, records, x["good"])
        )
        if not rest:
            raise ValueError("empty instruction")
        x = dict(x, content=intro + rest, removed=x["spans"], spans=[])
    return x


def reverse(public):
    out = copy.deepcopy(public)
    head, card, end = fields(public[1]["content"])
    card["可引用历史"].reverse()
    out[1]["content"] = (
        head
        + "学情记录\n"
        + json.dumps(card, ensure_ascii=False)
        + "\n预测诊断："
        + end
    )
    return out
