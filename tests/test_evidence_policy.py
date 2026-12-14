import json

import pytest

from scripts.experiments.study_cards import evidence_policy as e
from scripts.experiments.study_cards.evidence_write import make


def sample(past):
    return {
        "public": [
            {"role": "system", "content": "数学教师"},
            {
                "role": "user",
                "content": "当前题\n[7]\n题干\n知识点: 除法\n时间: 2021-03-04\n结果: 错误\n学情记录\n"
                + json.dumps({"可引用历史": past}, ensure_ascii=False)
                + "\n预测诊断：Conceptual Gap\n教学策略：Conceptual Explanation\n请直接写教学反馈。",
            },
        ],
        "private": "教师禁用信息",
    }


def history(n, result="正确"):
    return f"[{n}]\n旧题{n}\n知识点: 除法\n时间: 2021-03-01\n结果: {result}"


@pytest.mark.parametrize("records", [[], [history(7)], [history(1, "错误")]])
def test_abstention(records):
    key, messages = make(sample(records), {})
    assert key is None and "禁止回忆" in messages[1]["content"]
    assert "教师禁用信息" not in str(messages)


def test_reversal_and_revocation():
    candidates = [history(1), history(2)]
    scores = {"[7]-[1]": 0.73, "[7]-[2]": 0.85}
    left = make(sample(candidates), scores)
    assert left == make(sample(candidates[::-1]), scores)
    assert left[0] == "2" and "旧题1" not in str(left)
    assert make(sample([history(1), history(2, "错误")]), scores)[0] == "1"
    assert make(sample([history(1)]), {"[7]-[1]": 0.499})[0] is None
    assert make(sample([history(1)]), {"[7]-[1]": 0.50})[0] == "1"


def test_duplicate_or_tied_time():
    with pytest.raises(AssertionError):
        e.split(sample([history(3).replace("2021-03-01", "2021-03-04")]))
    assert len(e.split(sample([history(3), history(3)]))[1]) == 1


def test_view_isolation():
    c, h = e.split(sample([history(1)]))
    x = str(e.message(c, h["1"]))
    assert all(
        t not in x for t in ["知识点:", "[1]", "2021-", "教师专用", "教师禁用信息"]
    )
    assert "正确选择为N" in str(e.message(c, h["1"], 0))
    assert "正确选择为Y" in str(e.message(c, h["1"], 1))
