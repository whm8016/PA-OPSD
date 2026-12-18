"""Replication contracts for actual training rows and the frozen sampler."""
import json
from pathlib import Path
import torch
import pytest
from scripts.experiments.study_cards.grounded_opd import replicate,run
ROOT=Path('outputs/pa_opsd/grounded_opd_bupt_20261215_r1/panel01')
def panel():
    return [json.loads(line) for line in (ROOT/'train.jsonl').read_text('utf8').splitlines()]

def test_paired_order():
    orders=[]
    for seed in [314,2718]:
        a,b=panel(),panel()
        assert replicate.prepare(a,'joint'+str(seed))==replicate.prepare(b,'sft'+str(seed))==seed
        assert a==b
        orders.append(tuple(x['id'] for x in a))
    orig=tuple(x['id'] for x in panel())
    assert len(set([orig,*orders]))==3
    assert all(sorted(o)==sorted(orig) for o in orders)

def test_real_ablations():
    rows,old=panel(),panel()
    assert replicate.prepare(rows,'fixed42')==42 and rows==old
    assert replicate.prepare(rows,'nodemo42')==42
    for a,b in zip(rows,old,strict=True):
        for k in b.keys()-{'teacher'}:assert a[k]==b[k]
        head=b['teacher'][1]['content'].split('\n教学示范中可参考的片段')[0]
        tail=b['teacher'][1]['content'].split('\n请按给定学情和指定策略写给学生。')[1]
        assert a['teacher'][1]['content']==head+'\n请按给定学情和指定策略写给学生。'+tail

class Stub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.default=torch.nn.Parameter(torch.ones(1))
        self.snapshot=torch.nn.Parameter(torch.zeros(1),requires_grad=False)
        self.active_adapter='default'
    def set_adapter(self,name):
        self.active_adapter=name
        self.default.requires_grad_(name=='default')
        self.snapshot.requires_grad_(name=='snapshot')
    def generate(self,crash=False):
        assert not torch.is_grad_enabled() and not self.training
        assert not any(t.requires_grad for t in self.parameters())
        assert self.active_adapter=='snapshot'
        if crash:raise ValueError
        return self.snapshot.item()

def test_sampling_restores_active():
    m=Stub()
    wrap=replicate.SnapshotSampler(m)
    assert wrap.generate()==0
    with pytest.raises(ValueError):wrap.generate(True)
    assert m.active_adapter=='default' and m.default.requires_grad and not m.snapshot.requires_grad

def test_forward_kl_gradients():
    x=torch.arange(33,dtype=torch.float32).reshape(11,3).requires_grad_()
    y=torch.flip(x.detach(),[1]).requires_grad_()
    loss=run.bridge.loss_fn(x,y,'forward')*0.5/4
    loss.backward()
    w=torch.tensor([3.]*8+[1.]*3)[:,None]
    torch.testing.assert_close(x.grad,(x.softmax(-1)-y.softmax(-1))*w/w.sum()/8)
    assert y.grad is None

def test_real_display_intervention():
    from scripts.experiments.study_cards.grounded_opd.order import swap
    from collections import Counter
    import copy
    dev=[json.loads(line) for line in (ROOT/'inputs/dev.jsonl').read_text('utf8').splitlines()]
    original=copy.deepcopy(dev)
    n=0
    for x in dev:
        y,meta=swap(x)
        assert x['id']==y['id'] and x['prediction']==y['prediction']
        if not meta:
            assert x==y
            continue
        n+=1
        a,b=meta['a'],meta['b']
        assert a==0 and b>0
        cards=[json.loads(r['public'][1]['content'].split('学情记录\n')[1].split('\n预测诊断')[0]) for r in (x,y)]
        left,right=[c.pop('可引用历史') for c in cards]
        assert cards[0]==cards[1]
        assert Counter(left)==Counter(right)
        assert left[a].endswith("结果: 正确") and right[a].endswith("结果: 错误")
        assert [k for k in range(len(left)) if left[k]!=right[k]]==[a,b]
        assert swap(y)[0]==x or len(left)>2
    assert n==110 and dev==original


def test_sampler_model_call_preserves_student_gradient():
    class Sim(Stub):
        def forward(self,x,*,scale):
            return self.default*x*scale
    m=Sim()
    wrap=replicate.SnapshotSampler(m)
    assert wrap.generate()==0
    wrap(torch.tensor([2.]),scale=3).sum().backward()
    assert m.default.grad.item()==6 and m.snapshot.grad is None
