from scripts.experiments.tutor_drift.cv import subset,schedule
from scripts.experiments.tutor_replay.fit import readout,compress
import torch

def test_negatives_disagree_when_likelihood_and_drift_disagree():
    init=torch.tensor([[-1.,-0.2,-3.],[-2.,-1.,-1.]])
    now=init+torch.tensor([[-.3,.1,.2],[.1,0.,-.5]])
    k=lambda mode,ep:schedule(mode,ep,now,init,torch.tensor([0,0]),[],42).tolist()
    assert k('live',1)==[0,2] and k('fixed',1)==[0,2]
    assert k('drift',0)==[0,2] and k('drift',1)==[2,0]
    assert k('hold',2)==[0,0] and k('reverse',2)==[0,2]

def test_held_target_excluded_from_support_retains_full_likelihood():
    torch.manual_seed(8)
    v=torch.arange(9)
    y=torch.tensor([1,2,3,5,6,7])
    h=torch.randn(6,4);w=torch.randn(11,4)
    t=compress(h,y,w,v)
    t.update(lens=torch.ones(6,dtype=torch.long),vocab=v,h=h,rows=y,y=y)
    train=torch.tensor([1,2,3])
    u=subset(t,[1],train)
    assert u['rows'].tolist()==[-1]*3
    x=torch.randn(3,3,requires_grad=True)
    val,top=readout(u,x)
    z=h[3:]@w.T
    z[:,train]+=x
    full=z.log_softmax(1)[torch.arange(3),y[3:]]
    assert torch.allclose(full,val.flatten(),atol=1e-6) and top.item()==z[0].argmax()
    assert torch.allclose(torch.autograd.grad(full.sum(),x)[0],torch.autograd.grad(val.sum(),x)[0],atol=1e-6)

def test_first_exposure_never_counts_unseen_step():
    from scripts.experiments.tutor_replay.joint_eval import exposure
    x={'prefix':[1,2,3],'edits':[[9],[5,6],[4]]}
    p=[1,2,3,9,7]
    a=exposure(x,p,[1,5,6],5)
    assert a['where']=='earlier' and not a['exact_fix'] and a['observed'] is None
    b=exposure(x,p,[1,2,3,151645],5)
    assert b['where']=='ended' and b['reaches']==1 and not b['exact_fix']
    c=exposure(x,p,[1,2,3,5,6],5)
    assert c['where']=='at' and c['exact_fix'] and c['whole_fix']
    assert exposure(x,p,p,9)['where']=='same_first'
