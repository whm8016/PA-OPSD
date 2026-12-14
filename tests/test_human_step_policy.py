import torch
from torch import nn
from torch.nn import functional as F

from scripts.experiments.math_tutor_opd.human_step_policy import bernoulli_kl, first_error, logits_for, supervised, visits


def test_first_stop_is_visited_and_future_is_not():
    z=torch.tensor([3.,-2.,1.])
    assert visits(z,torch.tensor([.5,.6,.1]))==2
    assert visits(z,torch.tensor([.99,.6,.1]))==1
    assert visits(z,torch.zeros(3))==3
    assert first_error(z)==2 and first_error(torch.zeros(2))==0


def test_binary_teacher_derivative_and_gold_gradient_at_last_step():
    z=torch.tensor([-.2,.4,1.],requires_grad=True)
    teacher=torch.tensor([.7,-.8,.3],requires_grad=True)
    grad, absent=torch.autograd.grad(bernoulli_kl(z[:2],teacher[:2]),[z,teacher],allow_unused=True)
    assert absent is None and grad[-1]==0
    assert torch.allclose(grad[:2],(z[:2].sigmoid()-teacher[:2].sigmoid())/2)
    grad,=torch.autograd.grad(supervised(z,torch.tensor([1.,1.,0.])),z)
    assert torch.allclose(grad[-1],z[-1].sigmoid()) and (grad[:2]<0).all()


def test_step_logit_uses_only_current_public_representation():
    head=nn.Linear(2,1)
    row={"raw":torch.tensor([1.,2.]),"hidden":torch.tensor([[2.,1.],[-1.,3.]])}
    full=logits_for(head,row)
    single=logits_for(head,{k:v[:1] for k,v in row.items()})
    assert torch.allclose(single[0],full[0])
    assert torch.allclose(full-row["raw"],F.linear(F.normalize(row["hidden"]),head.weight,head.bias).flatten())
