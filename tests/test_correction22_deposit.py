import math
import pytest
from scripts.experiments.correction22 import cueview,deposit
from scripts.experiments.correction22.evidence import Evidence


def test_joins_by_real_person():
    got=deposit.gradients(Evidence())
    assert got["targets"]["ce"]==dict(edited=13,demo=104,original=11,no_ce=0)
    assert got["targets"]["mix"]==dict(edited=19,demo=97,original=12,no_ce=0)
    assert got["targets"]["kl"]["no_ce"]==128
    assert got["pairs"]==22 and got["median_lag"]==11
    assert got["first_median"]==pytest.approx(3.56544511759)


def test_raw_exhibit():
    data,pins=cueview.extract("cueplan01")
    assert data["preview"] and not pins
    assert len(data["cases"])==22 and len(data["skip"])==6
    assert all(x["why"] for x in data["skip"])
    cases={z["i"]:z for z in data["cases"]}
    assert all(x["measure"] is None for x in cases.values())
    assert cases[19]["matches"] and not cases[47]["matches"]
    assert cases[47]["local"]["k"]==cases[47]["first"]["k"]
    a=cases[106]
    assert a["wrong"]=="14-122=108" and a["righted"]=="122-14=108"
    assert a["left"].endswith("相差了") and a["context"].endswith("相差了1")
    assert a["first"]["k"]==79 and a["local"]["k"]==84 and not a["used"]
    assert "4" not in a["teacher"]["rule"] and "2" not in a["teacher"]["rule"]


def test_round_trip_logit_prob_and_length():
    side={"n_old":2,"n_new":3}
    a=dict(old=.25,new=.5,top=16,margin=math.log(2),total=-1.,avg=0.,
           new_path=dict(lp=[-1.]*3,avg=-1.),old_path=dict(lp=[-1.]*2,avg=-1.))
    assert cueview.scalar(side,a)["old_lp"]==[-1.,-1.]
    with pytest.raises(AssertionError):cueview.scalar(side,dict(a,new=.1))
    with pytest.raises(AssertionError):cueview.scalar(dict(side,n_new=4),a)
    with pytest.raises(AssertionError):cueview.scalar(side,dict(a,avg=.12))
