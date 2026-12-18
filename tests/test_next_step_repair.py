import pytest

from scripts.experiments.study_cards.next_step.repair import change, PATCH


@pytest.mark.parametrize("i", [291, 327, 413])
@pytest.mark.parametrize("role", ["gold", "teacher"])
def test_split(i, role):
    old, replacement = PATCH[i]
    if role == "teacher":
        old = old.replace("！", "！\n").replace("。其实", "。\n其实")
    sentence = "开头" + old + "后文"
    expected = "开头" + replacement + "后文"
    assert change(sentence, i, role, "baseline") == sentence
    assert change(sentence, i, role, role) == change(sentence, i, role, "joint") == expected
    assert change(sentence, i, role, "teacher" if role == "gold" else "gold") == sentence
    with pytest.raises(ValueError):
        change(sentence + sentence, i, role, "joint")
    with pytest.raises(ValueError):
        change("开头后文", i, role, role)


def test_format_only():
    damaged = "5\times(\blacksquare+1)"
    fixed = r"5\times(\blacksquare+1)"
    assert change(damaged, 327, "teacher", "format") == fixed
    assert change(fixed, 348, "gold", "format") == fixed
    assert change(damaged, 348, "teacher", "joint") == damaged
    assert change("与其他内容无关", 1, "gold", "gold") == "与其他内容无关"
