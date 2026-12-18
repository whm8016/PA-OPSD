import pytest
import json
from scripts.experiments.tutor_repair.task import change, rank, facts, status, H, split
from scripts.experiments.tutor_repair.review import recompute


def case(seq=("1+", "2-", "3+")):
    h = [
        f"[{v[0]}]\n时间: 2021-01-01T10:00:00\n结果: "
        + ("正确" if v.endswith("+") else "错误")
        for v in seq
    ]
    msg = (
        "当前题\n[5]\n时间: 2022-01-01T00:00:00\n结果: 错误\n学情记录\n"
        + json.dumps({H: h}, ensure_ascii=False)
        + "\n预测诊断：D"
    )
    return dict(id="t", public=[{}, dict(content=msg)])


def pair():
    a = case()
    return a, change(a, split(a)[1][H][::-1])


def test_card_identity():
    a, b = pair()
    assert facts(a) == facts(b) == ("5", {"1", "3"}, {"2"})
    assert change(b, split(a)[1][H]) == a
    with pytest.raises(AssertionError):
        change(a, [])


def test_strict_clock():
    a = case()
    a["public"][1]["content"] = a["public"][1]["content"].replace(
        "2021-01-01T10", "2022-01-01T00"
    )
    with pytest.raises(AssertionError):
        facts(a)


def test_conflict():
    a = case(("1+", "1-", "2-", "5+"))
    assert facts(a) == ("5", set(), {"2"})
    assert not status(a, "[1]")["hit"]
    assert status(a, "[1]")["conflict"] and not status(a, "[1]")["outside"]


def test_evidence():
    a = case()
    assert status(a, "[5]和[1]、[2]")["hit"]
    assert not status(a, "[1]、[2]")["safe"]
    assert status(a, "[11]")["outside"]
    assert not status(a, "[5]")["outside"]
    assert status(a, "")["silent"]


def test_mining():
    assert rank(pair(), ["[4]", "[2]"]) is None
    assert rank(pair(), ["[3]", "[2]"])["target"] == "3"
    assert rank(pair(), ["[2]", "[1]"])["priority"] == 2
    assert rank(pair(), ["[3]", "[1]"])["target"] == "1"
    assert rank(pair(), ["[3]", "[1]"])["priority"] == 1
    assert rank(pair(), ["[1]", "[1]"])["priority"] == 0


def test_reduction():
    import math

    ex = [{"target": [1]}, {"target": [2, 3]}] * 4
    s = dict(
        lr=2e-5,
        batch=0,
        grad_norm=1,
        targets=[[-100, 1], [2, 3]] * 4,
        ce=[[0, math.log(2)], [math.log(4), math.log(4)]] * 4,
        direct=[[0, 1], [1, 1]] * 4,
        loss=(math.log(2) + math.log(4)) / 2,
        target_grad=[-0.5 / 8, -0.75 / 16, -0.75 / 16] * 4,
        max_grad_diff=1e-9,
        single_max_delta=0.0,
    )
    recompute(ex, [s])
    with pytest.raises(AssertionError):
        recompute(ex, [{**s, "loss": 1.0}])
