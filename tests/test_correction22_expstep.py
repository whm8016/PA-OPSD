import pytest
from scripts.experiments.correction22 import expstep
from scripts.experiments.correction22.readback import decode


def row(code,tokens=None,category="state",old=False):
    if tokens is None:tokens=[11,151645]
    x=dict(**decode(code,True),ntokens=len(tokens),reply="回答",empty=False,route=category)
    x["target"]=expstep.event(x)
    return expstep.outcome(x,tokens,{"available":True,"risk":old})


@pytest.mark.parametrize("name",expstep.ROUTES)
def test_risk_changes_with_category(name):
    assert row("R",category=name)["target"]==(name in ("altitude","division","change"))
    assert row("Pf",category=name)["target"]==(name=="state")
    assert row("Pm",category=name)["target"]==(name=="process")


def test_ending():
    assert row("Pt")["transfer_end"] and not row("Pt",tokens=[9,3])["transfer_end"]
    assert row("P",tokens=[7]*191+[151643])["guided_end"]
    assert row("P",tokens=[7]*191+[151645])["guided_end"]
    assert not row("P",tokens=[7]*192)["guided_end"]
    assert not row("D")["guided_end"] and not row("X")["guided_end"]
    assert not row("Ph",old=True)["guided_end"]
    with pytest.raises(AssertionError):
        row("P",tokens=[7,151645,8])


def test_corrections_and_new_failures():
    cases=[("Pf","Pt"),("Pf","Pm"),("Cf","X"),("Pf","D"),("P","Pf")]
    table=expstep.compare([dict(i=i,q=str(i//2),public=row("P"),generic=row(a),lesson=row(b),active=True)
                       for i,(a,b) in enumerate(cases)])
    assert table["n"]==5 and table["new"]["n"]==1 and table["cleared"]["n"]==4
    assert table["cleared"]["progress"]==2 and table["cleared"]["guided_end"]==1
    assert table["cleared"]["transfer_end"]==1 and table["cleared"]["direct"]==1
    assert table["cleared"]["uncertain"]==1 and table["cleared"]["unsupported"]==1
    assert table["delta"]["target"]["diff"]==-3/5
    assert table["delta"]["guided_end"]["diff"]==0
