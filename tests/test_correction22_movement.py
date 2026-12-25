from itertools import combinations
import math
import pytest
from scripts.experiments.correction22.movement import geometry


def test_true_midpoint_in_effective_weights():
    p=dict(parent=(0,0),ce=(2,0),kl=(0,4),mix=(1,2))
    table={a+"-"+b:{"effective_l2":math.dist(p[a],p[b])} for a,b in combinations(p,2)}
    z=geometry(table)
    assert z["gap"]==pytest.approx(0,abs=1e-7)
    assert z["mean_update"]==pytest.approx(math.sqrt(5))
    assert z["cosine"]["ce_kl"]==pytest.approx(0,abs=1e-14)


def test_movement_is_translation_invariant():
    p=dict(parent=(6,7),ce=(7,7),kl=(5,7),mix=(6,9))
    table={a+"-"+b:{"effective_l2":math.dist(p[a],p[b])} for a,b in combinations(p,2)}
    z=geometry(table)
    assert z["gap"]==pytest.approx(2)
    assert z["cosine"]["ce_kl"]==pytest.approx(-1)
    assert z["relative_to_mix"]==pytest.approx(1)
    table["ce-kl"]["effective_l2"]=9
    with pytest.raises(AssertionError):geometry(table)
