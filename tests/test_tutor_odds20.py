from scripts.experiments.tutor_loss20.odds import odds,metrics
import pytest
import math

def pair(a,b):
    return dict(yes=a,no=b,neutral=.001)

def test_label_change_with_positive_bias():
    good,bad=pair(.15,.001),pair(.4,.02)
    z=metrics([good,bad,bad,good])
    assert z["strict"]==0 and z["all_positive"]==1 and z["same_id_correct"]==z["odds_both"]==1
    assert z["yes_both"]==0 and z["minus_no_both"]==1
    assert z["same_id_shift"]==pytest.approx(math.log(150/20))

def test_position_and_ties_are_not_evidence():
    good,bad=pair(.1,.01),pair(.1,.2)
    z=metrics([good,bad,good,bad])
    assert z["strict"]==z["odds_both"]==z["same_id_correct"]==z["same_id_shift"]==0
    assert z["odds_old"]==1
    assert not metrics([good]*4)["odds_both"]
    assert metrics([good,bad,bad,good])["strict"]==1
    with pytest.raises(AssertionError):
        odds(pair(.7,.4))
