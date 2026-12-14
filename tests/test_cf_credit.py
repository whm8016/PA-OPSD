import torch
from scripts.experiments.study_cards.cf_credit import target,divergence

def test_add_mass_only_to_verified_positive_tokens():
    pos=torch.tensor([[1.,3.,4.,2.],[3.,0.,4.,3.]],requires_grad=True)
    neg=torch.tensor([[3.,1.,1.,3.],[1.,2.,1.,4.]],requires_grad=True)
    x=torch.zeros_like(pos,requires_grad=True)
    p,q=pos.softmax(-1),neg.softmax(-1)
    y,d=target(pos,neg,[0,1],12)
    z=p.clone()
    z[:,:2]+=12*(p-q)[:,:2].clamp_min(0)
    torch.testing.assert_close(y,z/z.sum(-1,keepdim=True))
    assert (y[:,2]<p[:,2]).all() and not y.requires_grad
    loss=divergence(x,y).mean()
    loss.backward()
    assert pos.grad is None and neg.grad is None
    torch.testing.assert_close(x.grad,(x.softmax(-1)-y)/2)
    assert all(0<i<1 for i in d['boost'])
def test_degeneracy():
    p=torch.randn(10,15)
    q=torch.randn(10,15)
    for n,s,k in [(p,[3,8],12),(q,[],12),(q,[0,1],0)]:
        y,stats=target(p,n,s,k)
        torch.testing.assert_close(y,p.softmax(-1))
        assert not stats['boost'].any()
        assert divergence(p,y).abs().max()<1e-6
