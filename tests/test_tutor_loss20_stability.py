import itertools
import pytest
from scripts.experiments.tutor_loss20 import stability as s


def test_all_four_bits_are_counted_once():
    rows=list(itertools.product((0,1),repeat=4))
    z=s.paired(rows,[str(i//2) for i in range(16)])
    assert z['count']==[8]*4 and z['n']==16 and z['qids']==8
    assert z['both_on']==z['both_off']==1
    assert (z['opposite'],z['once'],z['stable'])==(2,8,4)
    assert z['changes']==[dict(on=4,off=4,delta=0)]*2
    assert z['switch']==[8,8] and z['pp']==0
    assert z['ci_pp'][0]<0<z['ci_pp'][1]


def test_two_seeds_are_averaged_per_person_before_resampling():
    rows=[[1,0,1,0],[0,1,1,0],[1,0,0,0],[1,1,0,0]]
    z=s.paired(rows,['14']*4)
    assert z['pp']==-37.5 and z['ci_pp']==[-37.5]*2
    assert z['switch']==[3,2]
    assert z['both_off']==z['opposite']==z['once']==z['stable']==1
    assert z['changes']==[dict(on=1,off=2,delta=-1),dict(on=0,off=2,delta=-2)]


def test_dont_accept_bad_rows_or_change_metric_set():
    with pytest.raises(AssertionError):
        s.paired([[0,2,1,0]],['76'])
    with pytest.raises(AssertionError):
        s.paired([[0,1,1,0]],[])
    assert set(s.HEADS)==set(s.dash.MATH+s.dash.LOCAL)
    assert s.effect([1,0,0,1])==(-1,1,'opposite')
    assert s.effect([1,0,1,0])==(-1,-1,'gone')
    assert s.effect([0,0,1,1])==(0,0,'unchanged')
