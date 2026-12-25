from scripts.experiments.five23 import *
from scripts.experiments.five23.run import panel
from scripts.experiments.tutor_harness20.design import encode,tokenizer
import importlib.util
import sys
from unittest.mock import patch
import torch

def module():
    spec=importlib.util.spec_from_file_location('temp23',S/'learn.py')
    m=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{'original':object()}):
        spec.loader.exec_module(m)
    return m

def test_counts_and_same_inputs():
    data=panel()
    assert len(data)==128 and sum(x['active'] for x in data)==36
    assert data==rows(R/'data01/data.jsonl')
    tok=tokenizer()
    for x,z in zip(data,rows(A/'demo_fit01/result/rollouts.jsonl'),strict=True):
        assert encode(x['public'])==z['prompt']
        assert tok.decode(z['tokens'],skip_special_tokens=True)==tok.decode(x['demo'])
        if x['active']:
            assert tok.decode(x['fix'][x['k']:])==x['step']
            assert '核实依据：' not in str(x['public'])
            assert tok.decode(x['fix'][:3])=='小同学，'
            assert encode(x['teacher'])!=z['prompt']

def test_windows():
    f=module().matched_window
    assert f([1,2,3,4,5,6],[1,2,3,4,7,8,9],4)==(4,2)
    assert f([1,2,3,8,7],[1,2,3,4,7,8],4)==(4,0)
    assert f([1,2,3],[1,2,3,4,5],3)==(3,0)
    assert f([7,8,9],[1,2,3,7,8],3)==(0,2)
    assert f([1,2,3,9,9,9],[1,2,3,7,8],3)==(3,2)

def test_derivatives():
    m=module()
    y=torch.tensor([0,2,1])
    z=torch.tensor([[0.,2.,3.],[3.,1.,4.],[2.,3.,6.]],requires_grad=True)
    q=z.detach().flip(0)+torch.tensor([1.,3.,0.])
    m.loss_at(z,y.tolist(),1).backward()
    ce=z.detach().softmax(-1)-torch.eye(3)[y]
    ce[0]=0
    assert torch.allclose(z.grad,ce/2,atol=1e-7)
    z.grad=None
    m.loss_at(z,y.tolist(),0,q).backward()
    assert torch.allclose(z.grad,(z.detach().softmax(-1)-q.softmax(-1))/3,atol=1e-7)

def test_public_alignment():
    tok=tokenizer()
    for x in rows(A/'first_fit01/result/responses.jsonl'):
        assert tok.decode(x['tokens'])==x['content']

def test_real_optimizer_on_tiny_model(tmp_path):
    from types import SimpleNamespace
    m=module()
    torch.set_num_threads(1)
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora=torch.nn.ModuleDict({'default':torch.nn.Embedding(20,20),'snapshot':torch.nn.Embedding(20,20)})
            self.lora['snapshot'].requires_grad_(False)
        def logits(self,p,g,active='default'):
            return self.lora[active](torch.tensor((p+g[:-1])[-len(g):]))
    def batch(mode):
        torch.manual_seed(42)
        model=Toy()
        params=list(model.lora['default'].parameters())
        frozen=model.lora['snapshot'].weight.clone()
        opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
        logs=[]
        m.mode=mode
        m.ref=SimpleNamespace(op=SimpleNamespace(ids=lambda tok,x:x,logits=Toy.logits),
           tr=SimpleNamespace(frozen=lambda model,p,g:model.logits(p,g,'snapshot')),
           bridge=SimpleNamespace(sample=lambda *args:[[1,2,3,9,9],[1,2,3,7,7],[1,2,9]]),
           append=lambda p,x:logs.append(x))
        tok=SimpleNamespace(decode=lambda y:'小同学，' if y==[1,2,3] else 'step')
        ls=[dict(id=i,i=i,public=[2,5],teacher=[2,6],active=i>0,demo=[5,7,8],fix=[1,2,3,4,5],k=4 if i==2 else 3,step='step') for i in range(4)]
        m.step(model,tok,ls,'joint',opt,params,tmp_path,1)
        assert torch.equal(model.lora['snapshot'].weight,frozen)
        assert logs[-1]['kl_rows']==(2 if mode=='local' else 0)
        assert logs[-1]['matched']==2 and logs[-1]['student_change']>0
        assert logs[2]['fix']['coef']==.125
        assert logs[1]['fix']['coef']==(.375/4 if mode=='local' else .125)
        for item in logs[:4]:
            assert sum(item[k]['coef'] for k in ('demo','fix','kl') if k in item)==.25
    batch('blend')
    batch('local')
