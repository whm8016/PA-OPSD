"""Tiny full-vocabulary checks for the direction constraint, including degeneracies."""
import pytest
import torch
from scripts.experiments.study_cards.grounded_opd.conflict_loss import objective


@pytest.fixture
def example():
    student = torch.tensor([[.3,.4,.3], [.3,.4,.3], [.3,.4,.3], [.3,.4,.3]])
    plus = torch.tensor([[.5,.2,.3], [.5,.2,.3], [.5,.2,.3], [.5,.2,.3]])
    other = torch.tensor([[.2,.45,.35], [.2,.5,.3], [.5,.2,.3], [.3,.4,.3]])
    return student.log().requires_grad_(), plus.log(), other.log()


def test_smallest_mixture(example):
    s, q, r = example
    loss, target, w, tr = objective(s,q,r,'project')
    assert not target.requires_grad and not w.requires_grad
    assert torch.allclose(target.sum(1), torch.ones(4))
    a, b = s.softmax(-1)-q.softmax(-1), s.softmax(-1)-r.softmax(-1)
    assert tr['alpha'][2:] == [0.,0.]
    assert tr['alpha'][0] == pytest.approx(2/3)
    for i in [0,1]:
        t=tr['alpha'][i] - .001
        assert ((1-t)*a[i] + t*b[i])@b[i]<0
    loss.backward()
    assert torch.allclose(s.grad, w[:,None]*(s.detach().softmax(-1)-target), atol=2e-7)
    assert torch.min((s.grad*a).sum(-1)) >= -1e-7
    assert torch.min((s.grad*b).sum(-1)) >= -1e-7
    assert s.grad[0].norm() > 1e-3
    assert s.grad[1].norm() < 1e-7


@pytest.mark.parametrize('length', [1,7,8,9,191,192])
def test_controls(length):
    rng=torch.Generator().manual_seed(413)
    s,q,r=[torch.randn(length,31,generator=rng) for _ in range(3)]
    s.requires_grad_()
    q[0]=s[0].detach()+torch.arange(31)%2
    r[0]=s[0].detach()-torch.arange(31)%2
    _,_,w,base=objective(s,q,r,'project')
    _,_,v,shift=objective(s,q,r,'shift')
    _,target,u,pos=objective(s,q,r,'position')
    assert base['alpha'][0]>0
    assert torch.equal(w,v) and w.sum().item()==pytest.approx(1)
    assert torch.equal(torch.tensor(shift['alpha']),torch.tensor(base['alpha']).roll(length//2))
    assert torch.allclose(target, q.softmax(-1))
    assert min(pos['after'])<0 and all(a==0 for a in pos['alpha'])
    assert (u.diff()>0).all() and u.sum()<1 and u.min()>0
    if length>8:assert w[0]/w[8]==pytest.approx(3)


def test_reject_trainable_teacher(example):
    s,q,r=example
    with pytest.raises(AssertionError):
        objective(s,q.requires_grad_(),r,'project')
