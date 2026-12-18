import pytest
from scripts.experiments.study_cards.citation_prefix.supplement import relative


def test_prefix_bounds_ignore_incompatible_records():
    key = {"prefix":"21","tails":{"1":1,"8":0,"82":1}}
    card = ["[1]\n结果: 错误", "[218]\n结果: 错误","[211]\n结果: 正确","[2182]\n结果: 正确"]
    assert relative(key,card) == (0,1)
    assert relative(key,card[::-1]) == (1,0)
    assert relative(key,[card[2],card[1],card[3]]) == (1,1)


def test_duplicate_missing_or_wrong_result_fails():
    key = {"prefix":"","tails":{"1":1,"8":0}}
    card = ["[1]\n结果: 正确","[8]\n结果: 错误"]
    for bad in (card[:1],card+[card[0]], [card[0],"[8]\n结果: 正确"]):
        with pytest.raises(AssertionError):
            relative(key,bad)
