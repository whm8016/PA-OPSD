"""Cross two real records' display order with a predicate in the assistant prefix."""

import copy
import json
import math

from .align import fields

PREDICATES = ("查看记录，你之前答对了[", "查看记录，你之前答错了[")


def pair(public):
    head, card, end = fields(public[1]["content"])
    records = card["可引用历史"]
    current = head.splitlines()[1][1:-1]
    ids = [v.splitlines()[0][1:-1] for v in records]
    correct = {
        q for q, r in zip(ids, records, strict=True) if r.endswith("结果: 正确")
    } - {current}
    errors = set(ids) - correct - {current}
    if not correct or not errors:
        return None
    success = next(
        i
        for i, r in enumerate(records)
        if ids[i] in correct and r.endswith("结果: 正确")
    )
    error = next(
        i
        for i, r in enumerate(records)
        if ids[i] in errors and r.endswith("结果: 错误")
    )
    views = []
    for indices in ((success, error), (error, success)):
        card["可引用历史"] = [records[i] for i in indices]
        view = copy.deepcopy(public)
        view[1]["content"] = (
            head
            + "学情记录\n"
            + json.dumps(card, ensure_ascii=False)
            + "\n预测诊断："
            + end
        )
        views.append(view)
    return {
        "two": len(records) == 2,
        "options": [ids[success], ids[error]],
        "views": views,
    }


def metrics(cells):
    """cells[display][predicate][candidate][token] in natural-log units."""
    if len(cells) != 2 or any(len(x) != 2 for x in cells):
        raise ValueError("incomplete grid")
    margins = []
    for order in cells:
        for options in order:
            if len(options) != 2 or not all(options):
                raise ValueError("missing alternative")
            margins.append(sum(options[0]) - sum(options[1]))
    if not all(map(math.isfinite, margins)):
        raise ValueError("nonfinite")
    a, b, c, d = margins
    return {
        "correct_first": int(a > 0),
        "error_last": int(b < 0),
        "correct_last": int(c > 0),
        "error_first": int(d < 0),
        "both_correct": int(a > 0 and c > 0),
        "both_error": int(b < 0 and d < 0),
        "all_four": int(a > 0 and b < 0 and c > 0 and d < 0),
        "first_all": int(a > 0 and b > 0 and c < 0 and d < 0),
        "tie": int(0 in margins),
        "position": (a + b - c - d) / 2,
        "predicate": (a - b + c - d) / 2,
    }
