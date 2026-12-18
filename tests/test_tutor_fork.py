"""Test exactly the shipped function, without importing the CUDA engine."""
import ast
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
from scripts.experiments.tutor_fork import bank
def objective():
    path=Path(bank.__file__).parent/'worker.py'
    mod=ast.parse(path.read_text(encoding='utf8'))
    mod.body=[v for v in mod.body if getattr(v,'name',None)=='objective']
    assert len(mod.body)==1
    env={'torch':torch,'F':F}
    exec(compile(mod,str(path),'exec'),env)
    return env['objective']

@pytest.mark.parametrize('tag,k',[('pair',1),('token',1),('equation',6),('legacy',43)])
def test_gradient(tag,k):
    torch.manual_seed(1216)
    z=torch.randn((1,k,19),requires_grad=True)
    y=torch.arange(3,k+3).view(1,k)%19
    loss,expected=objective()(z,y,tag,3,5)
    loss.backward()
    assert torch.allclose(z.grad,expected,atol=1e-7)
    if tag=='pair':
        assert z.grad.count_nonzero()==2
        assert z.grad[0,0,3]<0 and z.grad[0,0,5]>0
        altered=z.detach().clone()
        altered[0,0,0]+=100
        assert loss==objective()(altered,y,tag,3,5)[0]
    else:assert torch.allclose(loss,F.cross_entropy(z.flatten(0,1),y.flatten()))
def test_reject_mismatch():
    with pytest.raises(AssertionError):objective()(torch.zeros(1,1,10),torch.tensor([[4]]),'pair',3,5)
