import torch
import pytest
from scripts.experiments.tutor_claims.objective import margins,loss_parts,check_gradient
from scripts.experiments.tutor_claims.blocks import pick

@pytest.mark.parametrize('weight',[0.,1.])
@pytest.mark.parametrize('sign',[1,-1])
def test_full_gradient(weight,sign):
    torch.manual_seed(40)
    z=torch.randn(16,4,20,requires_grad=True)
    y=torch.tensor([[-100,-100,1,2],[-100,4,7,11]]*8)
    signs=torch.tensor([1,-1,-1,1,-1,1,1,-1])*sign
    val,rec=loss_parts(z,y,signs,weight)
    val.backward()
    info=check_gradient(z,y,signs,rec,weight)
    logits=z.detach().clone().requires_grad_(True)
    terms=[]
    for i in range(len(y)):
        terms.append(torch.stack([-torch.log_softmax(logits[i,j],0)[k] for j,k in enumerate(y[i]) if k>=0]).mean())
    label=[2*i+int(v<0) for i,v in enumerate(signs)]
    truth=torch.stack([terms[j] for j in label]).reshape(2,4)
    wrong=torch.stack([terms[j^1] for j in label]).reshape(2,4)
    expected=truth.mean()+weight*torch.log1p((.5+truth.mean(1)-wrong.mean(1)).exp()).mean()
    expected.backward()
    assert torch.allclose(val,expected) and torch.allclose(z.grad,logits.grad,atol=1e-7)
    assert sum(c>0 for c in info['coeff'])==8
    assert sum(c<0 for c in info['coeff'])==8*int(weight>0)

def test_nuisance_cancels():
    y=torch.tensor([1,-1,-1,1])
    for cue in [torch.tensor([12.,8.,14.,10.]),torch.zeros(4)]:
        # The student and old exercise contribute additive shifts.
        s=cue+2*y
        nll=torch.stack([torch.full_like(s,20),20+s],1).reshape(8,1)
        _,_,cell=margins(nll,torch.ones_like(nll).bool(),y)
        assert cell.mean()==2
    with pytest.raises(AssertionError):margins(nll,torch.ones_like(nll).bool(),torch.ones(4))

def test_different_error_allocator():
    pool=[dict(cur=x,hits=y,m=z) for x,y,z in [(1,4,2),(1,2,1),(2,3,0),(3,1,-1),(4,4,0)]]
    assert [x['cur'] for x in pick(pool,1216,3)]==[3,1,2]
    assert pick(pool,1216,2)[1]['hits']==2
    with pytest.raises(ValueError):pick(pool,1216,5)

def test_unequal_length_reporting():
    from scripts.experiments.tutor_claims.profiles import both,stats
    x=dict(key='pair',signs=[1,-1,-1,1],suffix=[[1,2,3],[1,4]],
           nll=[[1.,1.4],[1.7,1.],[1.7,1.],[1.,1.4]])
    a=both(x,x,'mean')
    b=both(x,x,'total')
    assert a['both'] and a['cell']==8 and not b['both'] and b['cell']==4
    assert b['direction'] and b['linked'] and b['ordered']
    assert stats([dict(a,qid='1'),dict(a,qid='1'),dict(b,qid='2')])['pair_macro']==0.5

def test_one_threshold_and_no_held_overlap():
    import numpy as np
    from scripts.experiments.tutor_claims.calibrate import crossfit,test
    m=[dict(cur=str(i),old=[v,'o'+str(i)],ids=[i]) for i,v in enumerate(['x','x','y','z'])]
    y=np.array([[1,-1,-1,1]*2]*4)
    s=5.+y
    t,info=crossfit(s,y,m)
    assert info['0']['training']==2 and info['3']['training']==3
    assert test(s,y,m,t)['both']==4 and test(s,y,m,t*0)['both']==0
    s[0]+=500
    assert crossfit(s,y,m)[0][0]==t[0]
