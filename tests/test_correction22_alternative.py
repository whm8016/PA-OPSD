"""Keep candidate suggestions separate from real training labels."""
import pytest
from scripts.experiments.correction22.alternative import parse,reference

def test_visible_reference():
    base="[67]\n填空\n结果: 错误"
    assert reference([base],"67-")==base and reference([base],"-") is None
    for link in ("66-","67+"):
        with pytest.raises(AssertionError):reference([base],link)
    with pytest.raises(AssertionError):reference([base,base],"67-")

def test_statement_agrees_with_sourced_marker():
    good="你答对过求面积的题。请先写出这题求高的式子，再告诉我底是哪条边。"
    for link in ("-","67-"):
        with pytest.raises(AssertionError):parse("0 448 "+link+" "+good)
    assert parse("0 448 67+ "+good)[0]["alternative"]==good
    assert parse("0 448 67- "+good.replace("答对过","没有答对"))[0]["link"]=="67-"
    with pytest.raises(AssertionError):parse("0 448 67+ "+good+"说明你已经掌握求高的办法。")
