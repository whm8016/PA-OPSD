"""Check the subset criteria, teacher preference, gradient direction and causal readout."""
import torch
import pytest
from scripts.experiments.correction22 import digits


@pytest.mark.parametrize("a,b,direct",[("减","除",True),("5","3",True),("8","1",True),
    ("被","减",False),("1","差",False),("百","百万",False),("让","的",False),
    ("1","11",False),("，","少",False),("０","１",False),("加","0",False)])
def test_selection(a,b,direct):
    assert digits.concrete(a,b)==direct


def attempt(v,ref):
    a=torch.tensor(v,dtype=torch.double)
    pp=a.softmax(-1)
    cmp=dict(top=int(a.argmax()),margin=float(a[1]-a[0]),old=float(pp[0]),new=float(pp[1]),
             direction=float(pp[1]-pp[0])-ref,avg=.2)
    return digits.check(a,0,1,cmp,dict(old=0.,new=ref))


def test_top_is_strict_when_requested():
    z=attempt([1,2,2],0.)
    assert z["chosen"] and z["among_top"] and z["mean_after"] and z["tied_at_max"]==2
    assert not z["unique"] and not z["all_four"]
    z=attempt([1,2,3],0.)
    assert z["prefer"] and not z["among_top"] and z["rank_new"]==2 and z["rank_old"]==3
    assert attempt([1,2,0],0.)["all_four"]


def test_preference_is_not_a_gradient_direction():
    z=attempt([0,1,0],.8)
    assert z["prefer"] and not z["toward"] and z["unique"] and not z["all_four"]


def test_segment_uses_independent_first_and_retains_all_next_words():
    first=torch.tensor([0.,1.,2.])
    b=torch.tensor([[11.,1.,2.],[3.,2.,1.]])
    q=digits.tails(b,first,[1,0])
    expected=[first.double().log_softmax(-1)[1].item(),b[1].double().log_softmax(-1)[0].item()]
    assert q==pytest.approx(expected,abs=1e-12)
    with pytest.raises(AssertionError):
        digits.tails(b,first,[0])
    with pytest.raises(AssertionError):
        digits.tails(b,first,[0,-1])
