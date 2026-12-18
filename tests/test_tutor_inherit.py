import torch
from scripts.experiments.tutor_inherit.step import project,masked_ce
def test_two_anchors():
    step,proof=project(torch.tensor([2.,1.,-1.]),[torch.tensor([1.,0.,0.]),torch.tensor([0.,1.,0.])])
    assert torch.allclose(step,torch.tensor([0.,0.,-1.]))
def test_duplicate():
    d=torch.tensor([1.,-1.])
    x,_=project(d,[torch.tensor([1.,0.]),torch.tensor([2.,0.])])
    assert torch.allclose(x,torch.tensor([0.,-1.]))
def test_free():
    d=torch.tensor([-1.,1.])
    x,_=project(d,[torch.tensor([1.,0.])])
    assert torch.equal(d,x)
def test_mask():
    z=torch.arange(12,dtype=torch.float).view(3,4).requires_grad_()
    loss=masked_ce(z,torch.tensor([0,1,2]),torch.tensor([False,True,False]))
    loss.backward()
    assert z.grad[1,1]<0 and not z.grad[[0,2]].count_nonzero()
