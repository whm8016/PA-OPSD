"""Reusing a score requires identical public context, ID, output IDs and text."""
import pytest
from scripts.experiments.correction22.startpoint import enforce,same

@pytest.mark.parametrize("changed",["prompt","prediction","tokens","content","id"])
def test_reuse_inputs(changed):
    x=dict(id=1,prompt=[23],prediction="a",tokens=[13,17],content="示范")
    assert same(x,x.copy())
    assert not same(x,{**x,changed:None})

def test_aggregate_calls():
    assert enforce((376,420),116,0)==912
    assert enforce((376,420),120,4)==916
    for prior,n,r in [((377,420),116,0),((376,421),116,0),((376,420),117,0),((376,420),120,5),
                     ((376,420),121,4),((376,420),0,1)]:
        with pytest.raises(AssertionError):enforce(prior,n,r)
