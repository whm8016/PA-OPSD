import pytest
import torch
from scripts.experiments.tutor_inherit.fork_probe import compare, losses

def test_first_divergence():
    r = dict(start=1, old=[2,0], new=[2,1])
    m = compare(torch.tensor([3.,1.,1.]),r,[2,0])
    assert m["position"] == 2 and m["gap"] == -2 and m["target"]["rank"] == 2
    assert m["target"]["ties"] == 2 and m["old"]["rank"] == 1
    with pytest.raises(AssertionError):
        compare(torch.ones(3),r,[0,0])

def test_distinct_contexts():
    r = dict(start=1, old=[2,0,1], new=[2,1,0,1], old_start=2,new_start=3,prompt=[1])
    def fwd(p,ids):
        assert p == [1]
        z = torch.zeros(len(ids),3)
        z[0,2] = 50
        z[-1,1] = 10 if ids == r["old"] else -10
        return z
    m = losses(fwd,r)
    assert m["repair"] == pytest.approx(1.0986123)
    assert m["guard_old"] < .001 and m["guard_new"] > 10
