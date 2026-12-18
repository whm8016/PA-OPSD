import math

import pytest

from scripts.experiments.study_cards.citation_prefix.effects import citation, estimate
from scripts.experiments.study_cards.citation_prefix.tree import nodes, probability


def test_sum_short_id_and_extension():
    tails={"1":1,"11":0,"2":0}
    assert nodes(tails)==["","1","2","11"]
    logs=[[math.log(.05)]*11 for _ in nodes(tails)]
    data=probability(tails, logs)
    assert data["success"]==pytest.approx(.05**2)
    assert data["wrong"]==pytest.approx(.05**3+.05**2)
    assert data["shared_wrong"]==pytest.approx(.05**3)
    assert data["lost"]==pytest.approx(.05-.05**2)
    assert data["drift"]==pytest.approx(.05-.05**2-.05**3)


def test_impossible_or_partial_tree():
    tails={"1":1,"3":0}
    with pytest.raises(AssertionError):
        probability(tails,[[0.]*11]*3)
    with pytest.raises(ValueError):
        probability(tails,[[math.log(.02)]*11]*2)


def test_exact_brackets_and_all_mentions():
    def readout(text):
        return citation(text,"123",{"13"},{"13","7"})
    assert readout("[123]和[13]和[13]")["only"]
    assert readout("[123][13,7]")["none"]
    assert not readout("[13][7]")["only"]
    assert readout("[13][7]")["wrong"]
    assert readout("[13][78]")["outside"]
    assert readout("[13][78]")["first"]


def test_equal_study_and_equal_question_not_the_same():
    s=estimate([.8,.8,-.8],["A","A","B"])
    assert s["equal"]==pytest.approx(0) and s["mean"]==pytest.approx(.8/3)
    assert s["clusters"]==2 and s["wtl"]==[2,0,1]
    assert estimate([0,0,0],["A","A","B"])["p"]==1
