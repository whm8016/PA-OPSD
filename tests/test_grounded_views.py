import json
from copy import deepcopy

import pytest

from scripts.experiments.study_cards.grounded_opd import align, panel


def example():
    def question(i, outcome):
        return f"[{i}]\n单选: 题干\n知识点: 数与运算, 倍数\n时间: 2020-01-0{i}\n结果: {outcome}"

    records = [question(1, "错误"), question(2, "正确")]
    prompt = "当前题\n" + question(3, "错误") + "\n学情记录\n"
    prompt += json.dumps({"可引用历史": records}, ensure_ascii=False)
    prompt += "\n预测诊断：Conceptual Gap\n教学策略：test"
    public = [{"role": "system", "content": "s"}, {"role": "user", "content": prompt}]
    gold = {
        "public": public,
        "id": "1",
        "prediction": "Conceptual Gap",
        "content": "你做对了[1]！还有[999]。想想[3]能怎么计算？",
    }
    notes = deepcopy(gold)
    notes["teacher"] = deepcopy(public)
    notes["teacher"][1]["content"] += "\n备课\n你是一位亲切的小学数学老师。"
    return gold, notes


def test_two_views_share_target_and_teacher():
    x, n = example()
    before = deepcopy(x)
    y = align.make(x, n, "paired")
    assert x == before and y == align.make(x, n, "repair")
    assert panel.BRACKET.findall(y["content"]) == ["2", "3"]
    assert y["teacher"] == panel.make(x, n)["teacher"]
    assert align.reverse(align.reverse(y["public"])) == x["public"]
    assert align.reverse(y["public"]) != x["public"]
    assert y["public"] == x["public"]


def test_repair_does_not_invent_success():
    x, n = example()
    x["public"][1]["content"] = x["public"][1]["content"].replace("正确", "错误")
    n["public"] = deepcopy(x["public"])
    n["teacher"][1]["content"] = n["teacher"][1]["content"].replace("正确", "错误")
    y = align.make(x, n, "paired")
    assert y["content"] == "想想[3]能怎么计算？"
    x["content"] = "你做对了[2]！"
    with pytest.raises(ValueError, match="empty instruction"):
        align.make(x, n, "paired")


def test_reject_mismatch_and_preserve_supported_text():
    x, n = example()
    x["content"] = "还记得[2]吗？请算出三倍。"
    assert align.make(x, n, "paired")["content"] == x["content"]
    n["id"] = "2"
    with pytest.raises(ValueError, match="misaligned"):
        align.make(x, n, "paired")
