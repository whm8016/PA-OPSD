import torch
import pytest
from scripts.experiments.study_cards.citation_prefix import swap_core


def setup():
    torch.manual_seed(42)
    y = torch.randn(9, 11, requires_grad=True)
    z = torch.randn(11, requires_grad=True)
    t = torch.randn_like(y)
    d = {"k":3, "pos":[1,3], "neg":[5,7]}
    return y,z,t,d


@pytest.mark.parametrize("arm",["repeat","swap"])
def test_localized_gradient(arm):
    y,z,t,d=setup()
    raw = y.square().mean()
    u=y[3].clone().detach().requires_grad_() if arm=="repeat" else z
    value, record=swap_core.backward(y,t,raw,d,arm,4,u,(0,2))
    q=y.detach().clone().requires_grad_()
    other=u.detach().clone().requires_grad_()
    def ce(v):
        return -torch.log(v[[1,3]].exp().sum()/v[[1,3,5,7]].exp().sum())
    loss=.49*q.square().mean()+.005*(ce(q[3])+ce(other))
    (loss/4).backward()
    assert value==pytest.approx(loss.item(),abs=2e-7)
    torch.testing.assert_close(y.grad,q.grad,atol=1e-9,rtol=1e-5)
    torch.testing.assert_close(u.grad,other.grad,atol=1e-9,rtol=1e-5)
    assert t.grad is None and record["other"]["norm"]>0
    assert torch.count_nonzero(u.grad)==4
    assert (u.grad[[1,3]]<0).all() and (u.grad[[5,7]]>0).all()


def test_no_event_no_auxiliary():
    y,z,t,d=setup()
    raw=y.square().mean()
    v,a=swap_core.backward(y,t,raw,None,"swap",4)
    assert a is None and v==.5*raw.item()
    torch.testing.assert_close(y.grad,y.detach()/(4*y.numel()))
    assert z.grad is None


def test_rejects_teacher_and_incomplete_view():
    y,z,t,d=setup()
    with pytest.raises(ValueError):
        swap_core.backward(y,t.requires_grad_(),y.mean(),d,"swap",4,z,(0,1))
    with pytest.raises(ValueError):
        swap_core.backward(y,t.detach(),y.mean(),d,"swap",4)
