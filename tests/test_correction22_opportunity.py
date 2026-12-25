import pytest
from scripts.experiments.correction22.opportunity import parse, evidence, describe, one

def test_opportunity_card_does_not_turn_an_error_into_a_success():
    x=dict(eligible=True,label="2",ok=False,visible=1)
    y=dict(eligible=True,label="1",ok=True,visible=2)
    assert evidence([x,y])["only_wrong"]
    assert not evidence([x,y])["right"]
    assert not evidence([])["any_direct"]
    assert not evidence([dict(x,eligible=False)])["any_eligible"]
    assert not evidence([x,dict(y,label="2")])["only_wrong"]
    t=describe([None,x,y,dict(y,visible=None,label="?")])
    assert t["labels"]["none"]==1 and t["n"]==4 and t["off_card"]==1 and t["direct_wrong"]==1

def test_opportunity_lines():
    assert parse("2 共用底角相等\n? 图片未给出",5)[1]["n"]==6
    with pytest.raises(AssertionError):parse("3 标签须固定",1)
    with pytest.raises(AssertionError):parse("1 短",1)

def test_opportunity_refuses_ties_and_same_stem():
    c=dict(t="2026-01-02",cluster="a",q="1",leaves=["除法"],body="某数除以8商2余3")
    d=dict(c,t="2026-01-01",j=2,q="2",y=0)
    a=dict(d,cluster="b",j=1,q="3",y=1)
    result,vis,_=one(1,c,[d,a],[])
    assert result["eligible"]==1 and result["picks"]["math_full"]["old"]=="3" and not vis
    assert result["picks"]["math_card"] is None
    with pytest.raises(AssertionError):one(1,c,[dict(a,t=c["t"])],[])
