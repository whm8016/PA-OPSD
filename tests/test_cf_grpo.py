import torch
from scripts.experiments.study_cards.cf_grpo import reward, advantages, policy_loss

def test_grounding():
    r=dict(now="本题有8个",history=["旧题有21本和8个","另一道有5个"])
    for k in [0,1]:
        x=dict(public=r,index=k)
        assert reward(x,"8个？")==0
        assert reward(x,"21和5？")==-1
        assert reward(x,"还记得21本吗？5个")==1
        r['history'].reverse()
        assert reward(x,"5个？")==1

def test_group():
    assert advantages([1]*4)==[0]*4
    assert abs(sum(advantages([-1,0,.75,1])))<1e-6

def test_clip():
    x=torch.tensor([[0.,0.]],requires_grad=True)
    loss=policy_loss(x,[1],1.)
    loss.backward()
    assert torch.allclose(x.grad,torch.tensor([[.5,-.5]]))
    x.grad=None
    policy_loss(x,[1],1.,torch.tensor([-2.])).backward()
    assert x.grad.abs().max()==0
