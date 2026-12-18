import json
from copy import deepcopy

import pytest

from scripts.experiments.study_cards.grounded_opd.record_readout import metrics, pair


def test_two_records_are_real_and_only_order_changes():
    card = {
        "正确数": 9,
        "可引用历史": [
            "[1]\n结果: 错误",
            "[2]\n结果: 正确",
            "[1]\n结果: 正确",
            "[3]\n结果: 错误",
        ],
    }
    text = (
        "当前题\n[4]\n学情记录\n"
        + json.dumps(card, ensure_ascii=False)
        + "\n预测诊断：X"
    )
    public = [{}, {"content": text}]
    before = deepcopy(public)
    p = pair(public)
    assert p["options"] == ["2", "3"]
    assert p["views"][0][1]["content"].endswith(
        '["[2]\\n结果: 正确", "[3]\\n结果: 错误"]}\n预测诊断：X'
    )
    assert p["views"][1][1]["content"].endswith(
        '["[3]\\n结果: 错误", "[2]\\n结果: 正确"]}\n预测诊断：X'
    )
    assert not p["two"] and public == before
    public[1]["content"] = text.replace("[3]", "[4]")
    assert pair(public) is None


def test_predicate_and_order_are_separable():
    a, b = [[-1.0], [-2.0]], [[-2.0], [-1.0]]
    faithful = metrics([[a, b], [a, b]])
    assert (
        faithful["all_four"] == 1
        and faithful["position"] == 0
        and faithful["predicate"] == 2
    )
    positional = metrics([[a, a], [b, b]])
    assert positional["first_all"] == 1 and positional["all_four"] == 0
    assert positional["predicate"] == 0 and positional["position"] == 2
    tied = metrics([[a, b], [a, [[-1.0], [-1.0]]]])
    assert tied["tie"] == 1 and tied["all_four"] == 0
    with pytest.raises(ValueError):
        metrics([[a, b]])
