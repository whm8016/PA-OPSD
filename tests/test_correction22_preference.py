import pytest
from scripts.experiments.correction22.preference import compare,segment


def test_gain_not_a_flip():
    r=compare([-1.,-0.5,0.,0.2,1],[-0.1,0.,0.1,-0.1,1.])
    assert (r["up"],r["down"],r["equal"])==(3,1,1)
    assert r["before"]==r["after"]==2
    assert r["to_new"]==r["lost"]==1
    assert r["shift"]>0


@pytest.mark.parametrize("a,b",[([],[]),([1],[]),([0],[float('nan')])])
def test_bad(a,b):
    with pytest.raises(AssertionError):compare(a,b)


def test_mean_each_side():
    assert segment({"a":[-2.,-2.,-2.],"b":[-3.]},[1,2,3],[2])==1
    with pytest.raises(AssertionError):
        segment({"a":[-2.,-2.,-2.],"b":[-3.]},[1,2],[2])
    with pytest.raises(AssertionError):
        segment({"a":[-2.],"b":[-3.]},[1],[1])

def test_archived_drafts_are_below_zero():
    from scripts.experiments.correction22.deposit import old_preference
    from scripts.experiments.correction22.evidence import Evidence
    stats=old_preference(Evidence())
    for item in stats.values():
        assert item["up"]==31
        assert item["before"]==item["after"]==0
        assert item["best"]<0


def test_read_completed_slot(monkeypatch):
    from scripts.experiments.correction22 import R, deposit
    from scripts.experiments.correction22.evidence import Evidence

    class OnlyFirst:
        def __truediv__(self,other):
            return R/other

        def glob(self,pattern):
            assert pattern=="slot*/queued.json"
            return [R/"slot01/queued.json"]

    monkeypatch.setattr(deposit,"R",OnlyFirst())
    assert deposit.slot_log(Evidence())["probe_fit51"]["forward"]==128
