"""The coefficient of a retained clause is normalized by its own target length."""
import pytest
from scripts.experiments.grounded42 import trim_trace as cut


def test_shortening_can_increase_the_coefficient():
    x,y,z=cut.fractions(160,20),cut.fractions(80,20),cut.fractions(80,0)
    assert y['batch_part']==2*x['batch_part']
    assert x['ce_part']==.125
    assert x['batch_part']==x['ce_part']*.5/4
    assert z['batch_part']==0 and z['per_position']==y['per_position']
    assert cut.fractions(2,1)['batch_part']==.0625


@pytest.mark.parametrize('n,m',[(0,0),(1,1),(2,-1),(4,5),(2.0,1)])
def test_must_count_eos_and_valid_span(n,m):
    with pytest.raises(AssertionError):
        cut.fractions(n,m)


def test_phrase_scope_is_per_person_and_exact():
    s='你当时用了乘法。现在先求宽。'
    v=cut.original_positions(s,'你当时用了乘法')
    assert v['start']==1 and v['n']==v['end'] and '乘法' in v['coverage']
    assert cut.original_positions(s,'你当时用了减法') is None
    assert cut.original_positions(s,None) is None
    with pytest.raises(AssertionError):cut.original_positions(s+s,'你当时用了乘法')
