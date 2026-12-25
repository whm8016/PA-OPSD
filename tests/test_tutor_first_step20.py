import pytest
from scripts.experiments.tutor_loss20.first_step import factors,ratio

@pytest.mark.parametrize("n,marked",[(1,[0]),(8,list(range(8))),(141,list(range(8))),(192,[]),(169,[8,9,10,11])])
def test_weight_ratio_normalized_per_person(n,marked):
    v=ratio(n,marked)
    assert sum(v)==pytest.approx(n)
    assert {j for j,a in enumerate(v) if a>1}==(set(marked) if len(marked)<n else set())
    if 0<len(marked)<n:assert max(v)/min(v)==pytest.approx(3)

def test_rotated_digits_preserve_cardinality():
    m=dict(evidence=[0,1,6],operator=[4,5])
    assert factors("b8",range(7),m)==[2,3,4]
    assert factors("b0",range(7),m)==list(range(7))
    assert factors("b5",range(7),m)==[0,1,6]
    assert factors("b6",range(7),m)==[4,5]
    with pytest.raises(AssertionError):
        ratio(4,[4])
    with pytest.raises(AssertionError):
        ratio(4,[0,0])
