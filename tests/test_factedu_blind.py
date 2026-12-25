"""No network calls. Check reference identity, blinding and rejection of invalid verdicts."""
from collections import Counter
import json

import pytest

from scripts.experiments.factedu import blind


@pytest.fixture(scope="module")
def rows():
    items = map(json.loads, blind.OLD.read_text(encoding="utf8").splitlines())
    out = []
    for index, item in enumerate(items, 1):
        question = item["public"][-1]["content"].splitlines()[1]
        _, note = item["teacher"][-1]["content"].split(blind.DELIMITER)
        out.append(dict(i=index, qid=question[1:-1], sid=item["id"], demo=item["content"], notes=note))
    return out


def test_exact_reference_and_balanced_order(rows):
    refs = blind.load_refs(rows)
    frozen = blind.REF.with_name("delivery.jsonl").read_text(encoding="utf8").splitlines()
    assert refs == {r["i"]: {"demo": r["R"], "notes": r["T"]} for r in map(json.loads, frozen)}
    assert Counter(blind.assignment(r)["A"] for r in rows) == {"auto": 64, "ref": 64}


def test_identity_errors_fail_closed(rows):
    for field in ("sid", "qid", "i", "demo", "notes"):
        with pytest.raises(ValueError):
            blind.load_refs([{**rows[0], field: "changed"}, *rows[1:]])
    with pytest.raises(ValueError):
        blind.load_refs(rows[:-1])


def sample(i):
    history = [{"id": "13", "question": "一加几", "time": "2021-01-01", "correct": None, "label": "秘密"}]
    row = dict(i=i, qid="8", question="二加几", sid="秘密", history=history, demo="秘密", notes="秘密")
    auto = dict(demo="之前你画图算得快", notes="内部讨论", metadata="秘密")
    ref = dict(demo="试试看", notes="先画图", metadata="秘密")
    return row, auto, ref


def verdict():
    return {code: {role: {"L": 0, "G": 1, "issues": []} for role in blind.ROLES} for code in "AB"}


@pytest.mark.parametrize("i", [1, 2])
def test_prompt_and_reversible_mapping(i):
    row, auto, ref = sample(i)
    prompt = blind.messages(row, auto, ref)
    assert "秘密" not in str(prompt)
    data = json.loads(prompt[-1]["content"])
    assert set(data) == {"当前题", "可见历史", "A", "B"}
    assert data["可见历史"][0]["correct"] is None
    first = "A" if data["A"]["demo"] == auto["demo"] else "B"
    answer = verdict()
    answer[first]["demo"]["issues"].append(["P", "画图算得快", "日志无速度和解法"])
    decoded = blind.parse(row, auto, ref, json.dumps(answer))
    assert not decoded["ref"]["demo"]["P"]
    assert not decoded["auto"]["notes"]["P"]
    assert decoded["auto"]["demo"]["P"] is True
    assert decoded["auto"]["demo"]["L"] is False
    assert "画图算得快" in decoded["auto"]["demo"]["reason"]


@pytest.mark.parametrize("change", [
    {"G": "0"}, {"L": True}, {"G": 0.1}, {"extra": 0}, {"issues": "none"},
    {"issues": [["M", "不存在的引文", "无"]] }, {"issues": [["G", "画图", "无"]]},
    {"issues": [["M", "画图", ""]]}, {"issues": [["P", "画图"]]},
    {"issues": [["P", "画图", "无"], ["P", "画图", "无"]]},
])
def test_invalid_verdict_is_never_counted_as_clean(change):
    row, auto, ref = sample(1)
    answer = verdict()
    code = next(k for k, v in blind.assignment(row).items() if v == "auto")
    answer[code]["demo"].update(change)
    with pytest.raises(ValueError):
        blind.parse(row, auto, ref, json.dumps(answer))


def test_empty_text_duplicate_keys_or_missing_result():
    row, auto, ref = sample(1)
    with pytest.raises(ValueError):
        blind.messages(row, {**auto, "demo": " "}, ref)
    raw = json.dumps(verdict())
    for bad in (None, "{}", raw[:-1], '{"A":null,' + raw[1:]):
        with pytest.raises(ValueError):
            blind.parse(row, auto, ref, bad)
