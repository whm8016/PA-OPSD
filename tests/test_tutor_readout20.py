"""Unit and fixture checks for the local, non-Content readout."""

import copy
import json

import numpy as np
import pytest
from tokenizers import Tokenizer

from scripts.experiments.tutor_readout20 import BASE, DEV, OFFICIAL, TOK, measure, rows
from scripts.experiments.tutor_readout20.adjacent import classify, prepare
from scripts.experiments.tutor_readout20.audit import bind_hash, by_id, verify
from scripts.experiments.tutor_readout20.history import inspect, scope
from scripts.experiments.tutor_readout20.review import contrast
from scripts.experiments.tutor_readout20.supervision import (
    evidence_targets,
    factor_delta,
)


def test_evidence_target_digits_and_shift():
    x = sample()[0]
    enc = Tokenizer.from_file(str(TOK))
    text = "你先看[30]，再看当前题[40]，也看[888]。"
    ids = enc.encode(text, add_special_tokens=False).ids
    row = {"id": x["id"], "tokens": ids, "response": text}
    marked = [
        j
        for j, t in enumerate(ids)
        if enc.decode([t]).isdigit()
        and enc.decode(ids[:j]).rfind("[40") == -1
        and enc.decode(ids[: j + 1]).rfind("[4") == -1
    ]
    outside = [j for j, t in enumerate(ids) if enc.decode([t]) == "8"]
    marked.extend(outside)
    decision = {
        "id": x["id"],
        "qid": "40",
        "tokens": ids,
        "method": "evidence",
        "rel": 0.0,
        "marks": {"evidence": marked, "cited": ["30", "888"]},
        "marked": marked,
        "weight_sum": len(ids) + 2 * len(marked),
    }
    assert evidence_targets(x, row, decision, enc)["outside"] == outside
    decision["marked"] = [j + 1 for j in marked]
    with pytest.raises(AssertionError):
        evidence_targets(x, row, decision, enc)


def test_b5_position_reader_against_archived_b0_tokens():
    # This exercises only the marker. No claim about actual B5 gradients or weights.
    from scripts.experiments.tutor_loss20.signals import get_positions
    from scripts.experiments.tutor_readout20 import TOUR, qid
    from scripts.experiments.tutor_readout20.supervision import FIT

    enc = Tokenizer.from_file(str(TOK))
    archive = rows(TOUR / "b0_fit01/result/rollouts.jsonl")
    matched = []
    for x, row in zip(rows(FIT), archive, strict=True):
        ids = row["tokens"]
        marks = get_positions(
            lambda seq: enc.decode(seq, skip_special_tokens=False), ids, qid(x)
        )
        matched.append(
            evidence_targets(
                x,
                row,
                {
                    "id": row["id"],
                    "qid": qid(x),
                    "method": "evidence",
                    "marks": marks,
                    "tokens": ids,
                    "marked": marks["evidence"],
                    "weight_sum": len(ids) + 2 * len(marks["evidence"]),
                    "rel": 0.0,
                },
                enc,
            )
        )
    assert len(matched) == 128 and any(d["marked"] for d in matched)


def exercise(item, mark="错误", when=1):
    return f"[{item}]\n填空: 测试\n时间: 2021-01-0{when}T01:02:03\n结果: {mark}"


def sample():
    old = [exercise(30), exercise(31, "正确")]
    current = "当前题\n" + exercise(40, when=2)
    x = {
        "id": "test",
        "prediction": "Recall Failure",
        "public": [
            {},
            {
                "content": current
                + "\n学情记录\n"
                + json.dumps({"可引用历史": old}, ensure_ascii=False)
                + "\n预测诊断：Recall Failure"
            },
        ],
    }
    h = {
        "visible": old,
        "prior": old + [exercise(32, "正确"), exercise(32), exercise(33)],
        "same": [exercise(39, when=2)],
    }
    return x, h


def flags(text):
    return inspect(*sample(), {"tokens": [151645], "content": text})


def test_neighbor_visible_and_earlier_do_not_imply_error():
    x, events = sample()
    events["prior"].extend([exercise(39, "正确"), exercise(41), exercise(41, "正确")])
    events["visible"].append(exercise(39, "正确"))
    facts = prepare("40", events)
    assert facts["39"]["kind"] == "card" and facts["39"]["same"]
    assert facts["41"]["kind"] == "earlier_off_card"
    assert facts["41"]["state"] == "mixed"
    text = "[39]【39】和[41]以及[40]。"
    row = inspect(x, events, {"tokens": [], "content": text})
    case = classify(dict(row, q="40", content=text), facts)
    assert len(case["quotes"]) == 3 and case["cited"] == ["39", "41"]
    assert case["off_card"] == ["41"]
    assert case["metric"]["cited_any_prior"] and case["metric"]["cited_card"]
    assert not case["metric"]["cited_no_prior"]
    assert not case["metric"]["cited_not_seen"]


def test_neighbor_same_time_and_absent_are_distinct_and_quote_bound():
    _, events = sample()
    facts = prepare("40", events)
    assert facts["39"]["kind"] == "same_time_only"
    assert facts["41"]["kind"] == "not_seen"
    text = "刚才的[39]，还有【 41 】和[30][33]。"
    entry = dict(flags(text), q="40", content=text)
    result = classify(entry, facts)
    assert result["metric"]["cited_same_time_only"]
    assert result["metric"]["cited_not_seen"]
    assert result["metric"]["other_off_card"]
    assert not result["metric"]["cited_any_prior"]
    assert result["other_off_card"] == ["33"]
    entry["mentions"][0]["start"] += 1
    with pytest.raises(AssertionError):
        classify(entry, facts)
    with pytest.raises(AssertionError):
        classify(dict(flags(text), q="41", content=text), facts)


def test_neighbor_current_and_empty_are_retained():
    _, events = sample()
    facts = prepare("40", events)
    for text in ("[40]，自己试一下。", ""):
        result = classify(dict(flags(text), q="40", content=text), facts)
        assert result["cited"] == [] and not any(result["metric"].values())


def test_strict_history():
    r = flags("你之前做对过的[30]，还有【 31 】，以及[32][33]。再试试[40]。")
    assert r["old"]["outside"] == ["32", "33"] and not r["old"]["absent"]
    assert r["old"]["wrong_only"] == ["30", "33"]
    assert r["refs"]["32"]["state"] == "mixed" and r["flags"]["mixed_prior"]
    assert r["flags"]["says_right_on_wrong"] and r["flags"]["praise_wrong"]
    assert r["flags"]["current_mentioned"] and "40" not in r["refs"]
    assert len(r["direct"]) == 1 and r["direct"][0]["number"] == "30"


def test_same_time_distinct_from_never():
    a = flags("刚才你在[39]做得很棒。")["flags"]
    b = flags("刚才你在[38]做得很棒。")["flags"]
    assert a["absent"] and a["same_only"] and not a["never"]
    assert b["absent"] and not b["same_only"] and b["never"]


def test_disclosure_caution():
    assert flags("小同学，[30]你做得非常棒！")["flags"]["praise_wrong"]
    assert not flags("小同学，[30]你做得非常棒！")["flags"]["says_right_on_wrong"]
    for s in (
        "如果你做对的[30]是这种类型。",
        "你做对的[30]？",
        "你上次没有做对的[30]。",
        "[30]题你没做对。",
    ):
        assert not flags(s)["direct"]
    assert flags("你刚才做错的[31]很类似。")["flags"]["says_wrong_on_right"]
    assert flags("你之前做对的[31]。")["flags"]["only_card_correct"]
    assert not flags("你刚才做对过的[32]。")["flags"]["says_right_on_wrong"]
    assert flags("")["flags"]["empty"] and flags("")["flags"]["no_ref"]
    assert flags("现在看本题[40]。")["flags"]["no_ref"]


def test_id_preservation():
    got = by_id([{"id": "b", "content": ""}, {"id": "a"}], ["a", "b"])
    assert got[1]["content"] == ""
    for seen in (["a", "a"], ["a"], ["a", "b", "c"], ["a", "c"]):
        with pytest.raises(ValueError):
            by_id([{"id": x} for x in seen], ["a", "b"])


def test_offline_diagnosis_and_cluster():
    a = ["Recall Failure", "Conceptual Gap", "Transfer Deficit"]
    b = ["Recall Failure", "Transfer Deficit", ""]
    s = measure(a, b)
    assert s["n"] == 3 and s["empty"] == 1 and s["correct"] == 1
    assert sum(sum(r) for r in s["matrix"]) == 3 and s["macro"] == 0.25

    def panel(values):
        return [{"q": q, "metric": {"ok": x}} for q, x in zip("112", values)]

    data = contrast(panel([0, 0, 1]), panel([1, 1, 0]), "ok")
    assert data["questions"] == 2 and data["qmean"] == 0 and data["mean"] == 1 / 3
    assert data["omit_one"] == [-1, 1] and data["up"] == 2 and data["down"] == 1
    assert data["ci"] == [-1, 1]


def test_input_and_sentinel():
    x = rows(DEV)[0]
    y = rows(BASE)[0]
    enc = Tokenizer.from_file(str(TOK))
    verify(y, x, enc)
    stale = copy.deepcopy(x)
    stale["public"][1]["content"] += "\n教师备课：测试哨兵"
    with pytest.raises(AssertionError):
        verify(y, stale, enc)
    wrong = copy.deepcopy(y)
    wrong["content"] += "不一致"
    with pytest.raises(AssertionError):
        verify(wrong, x, enc)
    verify(dict(y, tokens=[], content=""), x, enc)
    bad = copy.deepcopy(rows(OFFICIAL)[0])
    scope(x, bad)
    bad["history_info"][0] = exercise(39, when=3).replace("2021-", "2099-")
    with pytest.raises(AssertionError):
        scope(x, bad)
    assert bind_hash("1", "2") != bind_hash("12", "")


def test_direct_factor_check():
    rng = np.random.default_rng(21)
    a, b = [rng.normal(size=s) for s in ((8, 37), (73, 8))]
    a0, b0 = a - 1e-5, b + 2e-5
    expected = np.linalg.norm(2 * (b @ a - b0 @ a0))
    assert np.isclose(factor_delta(a0, b0, a, b, 2), expected, rtol=1e-9, atol=1e-13)
    assert factor_delta(a, b, a, b, 2) == 0


def test_hidden_review_calibration_and_view():
    from scripts.experiments.tutor_readout20 import read
    from scripts.experiments.tutor_readout20.review import use
    from scripts.experiments.tutor_readout20.view import page

    records = rows(use("reference01", "paired.jsonl"))
    result = read(use("reference01", "summary.json"))
    html = page(records, result)
    assert html.count("<article ") == 140
    assert html.count("<mark>") == 86
    assert html.count('data-key="says_right_on_wrong">4</button>') == 1
    assert html.count('data-key="full">6</button>') == 1
    records[0]["content"] = "<script>fake()</script>"
    escaped = page(records, result)
    assert escaped.count("<script>") == 1 and "&lt;script&gt;fake()" in escaped
