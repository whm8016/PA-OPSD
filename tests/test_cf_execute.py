import pytest
from fractions import Fraction
import torch
from scripts.experiments.study_cards.cf_execute import values,compute,corrections,adjust


def test_equivalence():
    assert compute('(38−14)÷(7−3)')==compute('(38-14)/4')==6
    assert compute('1/3')==Fraction(1,3)
    with pytest.raises(ValueError):compute('5**3')
    with pytest.raises(ValueError):compute('import(1)')
    assert values('旧题：8\n本题：0/0')==[None,None]
    gold=values('旧题：6+3+2\n本题：3*4')
    draft='旧题：6*1+6/2+6/3\n本题：3+4'
    assert corrections(draft,gold,[draft.replace('*','+'),draft.replace('3+4','3*4'),draft.replace('3+4','3/0'),draft])==[-1,1,0,0]


def test_tilt():
    class Mock:
        def decode(self,ids,skip_special_tokens=True):
            return ''.join(['旧题：3','+','2\n本题：4','*','3','-','/',' '][i] for i in ids)
    s=[0,1,2,1,4]
    ref=[0,1,2,3,4]
    p=torch.full((len(s),8),.125)
    y,d=adjust(p,s,Mock(),ref)
    assert y[1,3]<p[1,3] and y[3,3]>p[3,3] and d['fix']>0 and d['veto']>0
    assert y[0,0]==p[0,0] and torch.allclose(y.sum(-1),torch.ones(5))
    assert not y.requires_grad
