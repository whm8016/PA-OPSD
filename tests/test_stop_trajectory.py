import numpy as np
import torch
from scipy.special import expit

from scripts.experiments.math_tutor_opd.prefix_readout import first_stop, public_probabilities
from scripts.experiments.math_tutor_opd.stop_trajectory import trajectory_kl


def test_relative_readout_stays_causal_and_uses_strict_threshold():
    z=[1.,3.,-2.,10.]
    values=public_probabilities(z,True)
    np.testing.assert_allclose(values,expit([1.,2.5,-3.,10.-1./3.]))
    np.testing.assert_array_equal(values[:2],public_probabilities(z[:2],True))
    assert first_stop([.6,.5,.3],.5)==3
    assert first_stop([.5],.5)==0


def test_trajectory_loss_and_gradient_match_explicit_distribution():
    z=torch.tensor([[1.,-.2,.3],[2.,1.,-.8]],dtype=torch.float64,requires_grad=True)
    q=torch.tensor([[-.2,1.,1.],[.3,-.7,.8]],dtype=z.dtype,requires_grad=True)
    valid=torch.tensor([[True,True,False],[True,True,True]])
    loss,reach=trajectory_kl(z,q,valid,"online")
    def stops(logits):
        p=logits.sigmoid()
        survival=torch.cat((torch.ones_like(p[:1]),p.cumprod(0)))
        return torch.cat((survival[:-1]*(1-p),survival[-1:]))
    expected=[]
    for i,n in enumerate([2,3]):
        a,b=stops(z[i,:n]),stops(q.detach()[i,:n])
        expected.append((a*(a.log()-b.log())).sum()/n)
    ref=torch.stack(expected).mean()
    grad,teacher_grad=torch.autograd.grad(loss,(z,q),allow_unused=True)
    torch.testing.assert_close(loss,ref)
    torch.testing.assert_close(grad,torch.autograd.grad(ref,z)[0])
    assert grad[0,2]==0 and teacher_grad is None
    assert reach.requires_grad
    detached,visits=trajectory_kl(z,q,valid,"detached")
    torch.testing.assert_close(detached,loss)
    assert not visits.requires_grad
    assert not torch.allclose(grad,torch.autograd.grad(detached,z)[0])
