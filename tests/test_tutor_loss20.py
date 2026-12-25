"""Independent CPU checks against exact archived functions, including shift, EOS and masks."""
import ast
from pathlib import Path
import math
import zipfile
import torch
import pytest
from scripts.experiments.tutor_loss20 import P,R,sha,read

def extract(z,name,fn,scope):
    key="scripts/experiments/"+name+".py"
    tree=ast.parse(z.read(key).decode("utf8"))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==fn)
    exec(compile(ast.Module(body=[node],type_ignores=[]),key,"exec"),scope)
    return scope[fn]

@pytest.fixture(scope="module")
def funcs():
    d={"torch":torch}
    with zipfile.ZipFile(P/"code.zip") as z:
        for m,fn in (("action_distillation/train","jsd"),("study_cards/content_opsd","divergence"),
                     ("study_cards/content_opsd","logits"),("study_cards/bridge_opd","loss_fn")):
            extract(z,m,fn,d)
    return d

@pytest.mark.parametrize("n",[1,4,8,9,31,192])
@pytest.mark.parametrize("method",["forward3","forward_kl","reverse_kl","jsd"])
def test_direction_and_gradients(funcs,n,method):
    g=torch.Generator().manual_seed(950+n)
    s=torch.randn((n,37),generator=g,requires_grad=True)
    t=(torch.randn((n,37),generator=g)*2).requires_grad_()
    loss=funcs["loss_fn"](s,t,"forward") if method=="forward3" else funcs["divergence"](s,t,method)
    (loss*.125).backward()
    assert t.grad is None and s.grad is not None
    a=s.detach().double().softmax(-1)
    b=t.detach().double().softmax(-1)
    w=torch.ones(n,1,dtype=a.dtype)
    if method=="forward3": w[:8]*=3
    if method.startswith("forward"):
        expected=b*torch.log(b/a)
        direct=a-b
    elif method=="reverse_kl":
        z=torch.log(a/b)
        expected=a*z
        direct=a*(z-expected.sum(-1,keepdim=True))
    else:
        z=torch.log(2*a/(a+b))
        expected=.5*(a*z+b*torch.log(2*b/(a+b)))
        direct=.5*a*(z-(a*z).sum(-1,keepdim=True))
    assert abs(loss.item()-(expected*w).sum().item()/w.sum().item())<1e-6
    assert (s.grad.double()-direct*w/w.sum()*.125).abs().max().item()<4e-8

def test_shift_no_pad(funcs):
    class Echo(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p=torch.nn.Parameter(torch.zeros(()))
        def forward(self,input_ids,logits_to_keep,use_cache):
            assert not use_cache
            from types import SimpleNamespace
            return SimpleNamespace(logits=input_ids[:, -logits_to_keep:])
    for prompt in [[1,3],[10,11,12,14,45]]:
        for answer in [[4],[97,96,95],[29,99,2,88]]:
            assert funcs["logits"](Echo(),prompt,answer).tolist()==prompt[-1:]+answer[:-1]

def test_identical_teacher(funcs):
    y=torch.randn(13,17)
    for m in ["forward_kl","reverse_kl","jsd"]:
        s=y.clone().requires_grad_()
        loss=funcs["divergence"](s,y,m)
        loss.backward()
        assert abs(loss.item())<1e-6 and s.grad.abs().max()<1e-7

def test_fixed_training_input():
    from scripts.experiments.tutor_loss20.panel import dry
    p=dry()
    assert (len(p["fit_ids"]),len(p["dev_ids"]))==(128,140)
    assert not set(p["fit_ids"])&set(p["dev_ids"])
