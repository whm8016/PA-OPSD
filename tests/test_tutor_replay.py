import torch
from scripts.experiments.tutor_replay.fit import compress, readout, choose, loss
from scripts.experiments.tutor_replay.prepare import cut

def test_common_prefix_does_not_absorb_a_deletion():
    p,m,s=cut([[4,6,7,8],[4,7,8],[4,9,7,8]])
    assert p==[4] and s==1 and m==[[6,7],[7],[9,7]]

def test_exact_native_gradient():
    torch.manual_seed(4)
    h=torch.randn(6,7)
    w=torch.randn(17,7)
    v=torch.tensor([2,3,5,9,13])
    y=torch.tensor([2,0,9,4,1,6])
    r=(torch.randn(6,5)*.2).requires_grad_()
    t=compress(h,y,w,v)
    t.update(rows=torch.tensor([0,-1,3,-1,-1,-1]),lens=torch.tensor([2,1,3]),vocab=v)
    s,p=readout(t,r)
    full=h@w.T
    full[:,v]+=r
    target=full.log_softmax(1).gather(1,y[:,None]).flatten()
    native=torch.stack([a.mean() for a in target.split([2,1,3])])
    assert torch.allclose(s[0],native,atol=1e-6)
    assert p.item()==full[0].argmax()
    actual=torch.autograd.grad(s.sum(),r)[0]
    expected=torch.autograd.grad(native.sum(),r)[0]
    assert torch.allclose(actual,expected,atol=1e-6)
    assert actual[1].abs().sum()>0

def test_routing_and_gradients():
    q=torch.tensor([[-1.,-4.,-3.],[-4.,-5.,-1.],[-1.,-1.,-1.]],requires_grad=True)
    n=choose(q)
    assert n.tolist()==[0,2,0]
    value=loss(q,q.detach(),'live',torch.tensor([0,1]),n)
    value.backward()
    assert torch.equal(q.grad,torch.tensor([[.5,-1.,0.],[0.,-1.,.5],[0.,0.,0.]]))

def test_group_mean_and_fixed_vs_dynamic():
    q=torch.tensor([[-3.,-1.,-2.],[-1.,-4.,-2.],[-3.,-1.,-1.]])
    ref=-q
    for a in ('ce','live','both','wording','original','fixed'):
        t=lambda k:loss(q,ref,a,torch.tensor(k),choose(q))
        assert torch.allclose(t([0,1,2]),(2*t([0,1])+t([2]))/3)
    assert loss(q,ref,'live',torch.arange(3),choose(q))>loss(q,ref,'fixed',torch.arange(3),choose(ref))
