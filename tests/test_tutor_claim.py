import pytest,torch
from scripts.experiments.tutor_claim.build import *
from scripts.experiments.tutor_claim.loss import objective,priorities,classify
def test_span_autograd():
    torch.manual_seed(1216)
    for arm in ['live','static','pool','ce']:
        z=torch.randn(3,4,11,requires_grad=True)
        y=torch.tensor([[1,2,3,4],[-100,-100,7,9],[-100,4,2,6]])
        v,n,g=objective(z,y,arm)
        assert v.isfinite()
        v.backward()
        torch.testing.assert_close(z.grad,g,rtol=1e-5,atol=2e-7)
        assert not z.grad[y==-100].count_nonzero()
        assert z.grad[0,0,1]<0
        assert (z.grad[1,2,7]>0 if arm!='ce' else z.grad[1,2,7]==0)
def test_returns():
    bank=rows(PRE.parent/'tutor_claim_20261217_r1/bank03/train.jsonl')
    assert len(bank)==8
    for t in bank:
        for i,c in enumerate(t['traces']):
            y=c['prefix']+c['step']
            assert len(y)<=80
            assert classify(t,dict(tokens=y))==('known_bad' if i else 'known_good')
            assert classify(t,dict(tokens=y[:-1]))=='other'
            assert classify(t,dict(tokens=[0]+y[1:]))=='other'
def test_reweight():
    states={1:'other',2:'known_bad',3:'known_good',4:'other'}
    w=priorities(states,{1:'known_good'})
    assert sum(w.values())==pytest.approx(4)
    assert w[1]==w[2]>w[4]>w[3]>0
    assert priorities(states,{})[1]<w[1]
