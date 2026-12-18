import torch
from scripts.experiments.study_cards.cf_regret import weights


def test_bidirectional_support():
    g=torch.tensor([[3.,-2.],[-2.,3.],[3.,-2.],[3.,-2.]],requires_grad=True)
    q=torch.tensor([[-2.,3.],[-2.,3.],[3.,-2.],[3.,-2.]],requires_grad=True)
    p,w,d=weights(g,q,[1,0,1,0],'fork')
    assert not p.requires_grad and not w.requires_grad
    torch.testing.assert_close(w,torch.tensor([.625,.125,.125,.125]))
    assert d['conflict'][0]>.9 and not d['conflict'][1:].any()
    x=torch.randn_like(g,requires_grad=True)
    loss=-(x.log_softmax(-1)*p*w[:,None]).sum()
    loss.backward()
    torch.testing.assert_close(x.grad,(x.softmax(-1)-p)*w[:,None])
    assert g.grad is None and q.grad is None


def test_ablation_and_reset():
    g=torch.tensor([[4.,-3.]]*5)
    q=g.flip(1)
    for z in (g,q):
        _,w,_=weights(g,z,[0]*5,'fork')
        torch.testing.assert_close(w,torch.ones(5)/5)
    for mode in ('plain','sft'):
        _,w,_=weights(g,q,[1,0,0,0,1],mode)
        torch.testing.assert_close(w,torch.ones(5)/5)
    _,w,d=weights(g,q,[1,1,0,1,1],'fork')
    assert w[0]==w[3] and w[0]>w[1] and w[1]==w[4]
    _,w,_=weights(g,g,[1,0,0,0,0],'error')
    assert w[0]>.5
    _,w,_=weights(g,g,[1,0,0,0,0],'fork')
    torch.testing.assert_close(w,torch.ones(5)/5)
