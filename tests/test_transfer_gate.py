import numpy as np
import pytest

from scripts.experiments.study_cards.transfer_gate.context import P, T, encode
from scripts.experiments.study_cards.transfer_gate.trial import route


def public(when="01", current=123, past=124, extra=""):
    def text(day, q):
        return f"[{q}]\n单选: 同学有几张卡 question_{q}-image_0\n知识点: 计算\n时间: 2021-05-{day}T01:20:00\n结果: 正确"

    history = text(when, past) if past else ""
    msg = (
        "### INTERACTION HISTORY\n"
        + history
        + "\n\n### CURRENT QUESTION\n"
        + text("02", current)
        + "\n\n### MEMORY QUERIES\n"
        + extra
    )
    return {"messages": [{}, {"content": msg}, {"content": extra}]}


def test_protection():
    assert list(
        route([P, T, "Recall Failure", "Conceptual Gap"], [0.7, 0.4, 0.9, 0.9], 0.65)
    ) == [T, P, "Recall Failure", "Conceptual Gap"]


def test_timing():
    blank = encode(public(past=None))[1]
    np.testing.assert_equal(encode(public("02"))[1], blank)
    np.testing.assert_equal(encode(public(past=123))[1], blank)
    assert not np.allclose(encode(public())[1], blank)
    with pytest.raises(ValueError, match="future"):
        encode(public("03"))


def test_privileged_free():
    a = encode(public())
    b = encode(public(current=9999, past=435677, extra="传递答案 Transfer Deficit"))
    for x, y in zip(a, b, strict=True):
        np.testing.assert_equal(x, y)
