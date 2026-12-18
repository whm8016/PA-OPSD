import numpy as np
import torch
from scipy.sparse import csr_matrix
from scripts.experiments.tutor_signal.probe import restricted,group
from scripts.experiments.tutor_signal.active import hazard,acquire,design,fit,covariates
from scripts.experiments.tutor_signal.check import spans
from scripts.experiments.tutor_signal.score import evaluate,simulate
from scripts.experiments.tutor_signal.audit import classify

def test_restricted_does_not_drop_unchanged_winner():
    x=torch.tensor([[1.,-2.],[0.,1.]])
    z=restricted(x,torch.tensor([[True,True],[False,False]]),torch.tensor([3.,.25]),torch.tensor([2,0]),torch.tensor([[.05,1.],[2.,0.]]))
    expected=-torch.tensor([[1.,-1.05,3.],[2.,1.,.25]],dtype=torch.double).log_softmax(1)[[0,1],[2,0]]
    assert torch.allclose(z,expected,atol=1e-6)

def test_censor_later_sentences():
    x=csr_matrix([[1.,0.],[0.,1.],[8.,1.]])
    u,y=design(x,2)
    assert u.shape==(2,2) and y.tolist()==[0,1]
    assert design(x,0)[1].tolist()==[0,0,0]
    w,check=fit([x],[2],[0])
    assert w[0]<0<w[1] and check['after']<check['before']
    assert np.allclose(w,fit([u],[2],[0])[0])

def test_probability():
    p=hazard(np.zeros(3))
    assert p['p']==[.5,.25,.125] and p['none']==.125 and p['missing']==.375

def test_no_future():
    a=dict(stem='求差',t='先算出总和。',ends=[6])
    b=dict(a,t=a['t']+'再乘十。',ends=[6,10])
    assert covariates(a,'rich')[0]==covariates(b,'rich')[0]

def test_limited_budget_rank():
    a=[dict(missing=j) for j in range(20)]
    assert acquire(list(range(20)),'live',a,a[::-1],[])==list(range(12))
    assert acquire(list(range(20)),'frozen',a,a[::-1],[])==list(range(19,7,-1))

def test_intersection_and_position():
    assert spans(dict(ends=[3,6,9],text='abc123xyz'),dict(spans=[dict(l=3,r=6,original='123')]))==[2]
    m,h=evaluate([11,12,13],np.array([0,1,2]),[1,1,1],[0.,.5,1.])
    assert m['hit']==1 and m['auc']==1 and m['top']==[13,12,11]

def test_routing_audit():
    z=lambda tag:dict(tag=tag)
    data=dict(candidates=dict(base=z('E'),live=z('E'),ce=z('P')),choice={'pick_live':'live'})
    assert classify(data)=='有好稿仍漏选'
    data['candidates']['base']=z('P')
    assert classify(data)=='换坏原稿'
