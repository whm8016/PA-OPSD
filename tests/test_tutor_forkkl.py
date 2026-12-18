from itertools import product
from pathlib import Path
import pytest
import torch
from scripts.experiments.tutor_forkkl.objective import move,step_loss
from scripts.experiments.tutor_forkkl.evaluate import equal_question,holm
from scripts.experiments.tutor_forkkl.train import items,exposed,hits,elements
from scripts.experiments.tutor_forkkl.audit import aggregate
from scripts.experiments.tutor_forkkl.plan import rows,read,digest,common,inputs
from scripts.experiments.tutor_forkkl.pack import pack,unpack
from scripts.experiments.tutor_forkkl.moves import inner,delta
import numpy as np

F=Path('outputs/pa_opsd/tutor_forkkl_20261217_r1')

def test_mass_only_withdrawn_from_losers():
    p=torch.tensor([[.5,.3,.2],[.05,.8,.15]])
    c=torch.tensor([[.7,.1,.2],[.7,.1,.2]])
    r=torch.tensor([[.3,.3,.4],[.3,.3,.4]])
    z,m=move(p,c,r)
    assert torch.allclose(z,torch.tensor([[.1,.5,.4],[0,.825,.175]]),atol=1e-6)
    assert torch.allclose(m,torch.tensor([.40,.05]))
    assert torch.equal(move(p,c,c)[0],p)
    assert torch.allclose(move(c,c,r)[0],r)
    with pytest.raises(AssertionError):move(p,c,r.requires_grad_())

def test_transport_simplex_and_gradient():
    torch.manual_seed(1216)
    p,c,r=(torch.randn(80,101).softmax(-1) for _ in range(3))
    z,m=move(p,c,r)
    assert (z>=0).all() and (m>=0).all() and torch.allclose(z.sum(-1),torch.ones(80))
    assert torch.all((z-p)*(r-c)>=0)
    assert torch.allclose((z-p).abs().sum(-1)/2,m,atol=1e-6)
    raw=torch.randn_like(p,requires_grad=True)
    rec=step_loss(raw,z)
    assert rec['direct']==80 and rec['first']>0 and rec['last']>0
    assert torch.allclose(raw.grad,(raw.softmax(-1)-z)/160,atol=1e-7)
    assert c.grad is r.grad is p.grad is None

def test_extreme_disjoint_probabilities():
    p=torch.tensor([[0.,1.,0.],[0.,0.,1.]])
    c=torch.tensor([[1.,0.,0.],[0.,0.,1.]])
    r=torch.tensor([[0.,0.,1.],[1.,0.,0.]])
    z,m=move(p,c,r)
    assert torch.equal(z[0],p[0]) and torch.equal(z[1],r[1])
    assert m.tolist()==[0.,1.]
    assert step_loss(torch.zeros_like(p,requires_grad=True),z)['loss']>0

def test_question_clusters_and_ties():
    ds=[('x',1)]*7+[('y',-1),('z',1),('z',0),('u',0)]
    z=equal_question(ds)
    assert z['questions']==4 and z['gain']==.125
    signs=list(product([1,-1],repeat=4))
    assert z['p']==sum(abs(a-b+c/2)>=.5 for a,b,c,_ in signs)/len(signs)
    assert equal_question([('k',1)]*7)['p']==1
    assert equal_question([('k',0),('q',0)])['p']==1
    assert holm(dict(a=.1,b=.01,c=.06))==dict(a=.12,b=.03,c=.12)

def test_train_and_readout_are_separate():
    train,dev=items()
    assert train==rows(F/'fit03_in/train.jsonl') and dev==rows(F/'fit03_in/check.jsonl')
    seen=exposed([e for t in train for e in elements(t)])
    assert not any(hits(e,seen) for t in dev for e in elements(t))
    assert all('private' not in t and len(t['public'])==2 for t in dev)

def test_actual_old_trajectory_inputs():
    ts=list(inputs())
    assert ts==rows(F/'fit01_in/train.jsonl')
    for t in ts:
        a,b,c=[t['prompts'][k] for k in ['generic','skill','copy']]
        assert a[:3]==b[:3]==c[:3]
        assert a[-1]['content'].split('\n')[0]==b[-1]['content'].split('\n')[0]==c[-1]['content'].split('\n')[0]
        assert c[-1]['content'].split('\n',1)[1]==c[2]['content']
    assert common([1,2],[1,2,3])==2 and common([1,3],[1,2])==1

def test_no_fork_has_no_conditional_mean():
    xs=rows(F/'fit01/result/score.jsonl')
    x=next(v for v in xs if v['i']==30 and v['path']=='plain')
    y=aggregate([x])
    assert y['skill']['n']==0 and y['skill']['mean']['plain'] is None

def test_effective_lora_identity():
    rng=np.random.default_rng(1216)
    b,c,d=[rng.normal(size=(70,8)) for _ in range(3)]
    a,e,f=[rng.normal(size=(8,36)) for _ in range(3)]
    assert np.isclose(inner(delta(b,a,c,e),delta(d,f,c,e)),((b@a-c@e)*(d@f-c@e)).sum())

def test_archive_roundtrips_binary_values():
    rng=np.random.default_rng(1216)
    x,y=rng.bytes(4096),rng.bytes(4096)
    for z in (x,y):
        assert unpack(x,pack(x,z))==z
    with pytest.raises(AssertionError):unpack(x,b'!')
