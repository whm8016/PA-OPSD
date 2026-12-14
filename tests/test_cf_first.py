import torch
from scripts.experiments.study_cards.cf_first import first_credit

def test_earliest():
    a=torch.tensor([[.5,.5],[1.,0],[0.,1.]]).log().requires_grad_()
    b=torch.tensor([[.5,.5],[0.,1],[1.,0.]]).log().requires_grad_()
    p,w,d=first_credit(a,b,.6)
    torch.testing.assert_close(w,torch.tensor([.4/3,.4/3+.6,.4/3]))
    assert not p.requires_grad and not w.requires_grad
    assert d['survival'].tolist()==[1,1,0]

def test_equal_and_smooth():
    a=torch.randn(24,32)
    torch.testing.assert_close(first_credit(a,a,1)[1],torch.ones(24)/24)
    torch.testing.assert_close(first_credit(a,-a,0)[1],torch.ones(24)/24)
    p,w,d=first_credit(a,-a,.6)
    assert (w>.016).all()
    assert abs((d['tv']*d['survival']).sum()-1+(1-d['tv']).prod())<1e-6
