"""Exhaustively check the one-sided declarations against every small three-way teacher."""
import pytest
from scripts.experiments.grounded42.fork_weights import decide, scales
from scripts.experiments.grounded42.relative_weight import weights


def test_bounds():
    for den in (7,31):
        for i in range(den+1):
            for a,b in [(1.,2.),(.1,.5),(.3,.3),(3.,.5)]:
                p=i/den
                out=decide(p,a,b)
                for j in range(den-i+1):
                    pg=j/den
                    true_gap=b*(p-pg)-a
                    assert out['lo']<=true_gap<=out['hi']
                    if out['verdict']=='sample':assert true_gap>0
                    if out['verdict']=='gold':assert true_gap<0
                    if out['teacher_certifies']:assert p>pg
    assert decide(.75,1,2)['verdict']=='unknown'
    assert decide(.5,1,2)['verdict']=='unknown'
    assert decide(1,1,2)['verdict']=='sample'
    assert decide(.3,1,2)['verdict']=='gold'
    with pytest.raises(AssertionError):decide(1.2,1,2)


def test_normalization_lengths():
    for n in (1,7,8,9,109,192):
        coefs=[scales(125,n,k,.5) for k in range(min(n,125))]
        assert coefs[0][0]==pytest.approx(.5/4/125)
        assert coefs[-1][2]==pytest.approx(.5/4/n)
        if n<=8:assert coefs[0][1]==pytest.approx(coefs[-1][2])
        else:assert coefs[0][1]==pytest.approx(3*coefs[8][1])
    with pytest.raises(AssertionError):scales(3,9,3,.5)
    with pytest.raises(AssertionError):scales(23,30,8,.2)


def test_recover_all_position_weights():
    for c,m in [(81,83),(10,5),(65,8),(170,192),(119,17)]:
        w=weights(c,m,.5)
        a,b,u=scales(c,m,0,.5)
        assert w['ratio']==pytest.approx(b/a)
        assert w['flat']==pytest.approx(u/a)
        if m>8:assert w['late']==pytest.approx(scales(c,m,8,.5)[1]/a)
        else:assert w['late'] is None
        assert weights(c*2,m,.5)['ratio']==pytest.approx(2*w['ratio'])
    with pytest.raises(AssertionError):weights(57,128,.51)
