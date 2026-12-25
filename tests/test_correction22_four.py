import numpy as np
import pytest
from scripts.experiments.correction22 import R,rows
from scripts.experiments.correction22.four import compute
from scripts.experiments.correction22.review_cost import tokens
from scripts.experiments.correction22.viewer import display_note

def test_interaction_is_paired_by_person():
    s=compute(dict(mix=[3,4],ce=[2,3],jointdk=[3,4],demo=[4,5]),["x","x"])
    assert s["change"]["mean"]==2 and s["change"]["ci"]==[2,2]
    assert s["edges"]["mix-ce"]["mean"]==1
    assert s["edges"]["jointdk-demo"]["mean"]==-1
    assert s["edges"]["mix-jointdk"]["tie"]==2

def test_four_way_missing_and_bounds():
    s=compute(dict(mix=[3,4],ce=[2,np.nan],jointdk=[3,4],demo=[4,5]),["x","y"])
    a=s["change"]
    assert a["compared"]==1 and a["n"]==2 and a["mean"]==2
    assert a["ci"] is None and a["all_bounds"]==[1,3]
    z=compute(dict(mix=[np.nan],ce=[np.nan],jointdk=[np.nan],demo=[np.nan]),["q"])
    assert z["change"]["all_bounds"]==[-8,8] and z["change"]["mean"] is None
    with pytest.raises(AssertionError):
        compute(dict(mix=[0],ce=[2],jointdk=[3],demo=[4]),["q"])

def test_no_usage_on_failed_call():
    stats=tokens([dict(finish="length",empty=True,prompt=10,completion=6,total=16,accepted=False),
        dict(finish="stop",empty=False,prompt=14,completion=8,total=22,accepted=True),
        dict(accepted=False)])
    assert stats["all"]==dict(n=3,empty=1,prompt=24,completion=14,total=38)
    assert stats["no_response"]["n"]==1 and stats["no_response"]["total"]==0
    assert stats["length"]["empty"]==1 and stats["accepted"]["completion"]==8

def test_direction_erratum_only_affects_display():
    x=rows(R/"demoaudit01/targets.jsonl")[41]
    assert "30 要能被人数整除" in display_note(41,x["qid"],x["why"])
    assert display_note(40,x["qid"],x["why"])==x["why"]
    s=next(r for r in rows(R/"wrong01/pairs.jsonl") if r["i"]==41)
    assert (s["new"],s["old"])==("0","5")
    assert "30除以人数，余数应该是" in s["prefix"]
