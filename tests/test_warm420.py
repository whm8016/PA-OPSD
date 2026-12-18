"""Warm-start regression checks. No GPU and no grader."""
import pytest
import torch
from pathlib import Path
from scripts.experiments.study_cards.plan_a import warm, train

def test_stage_two_norm():
    gen=torch.Generator().manual_seed(5)
    a,b,a0,b0=[torch.randn(*shape,generator=gen,dtype=torch.float64) for shape in [(3,5),(9,3)]*2]
    assert warm.change(a,b,a0,b0,2)==pytest.approx((2*(b@a-b0@a0)).norm().item())
    assert warm.change(a,b,a,b,2)==pytest.approx(0.0,abs=1e-6)

def test_correct_parent():
    f=Path("outputs/pa_opsd/matched420_bupt_20261215_r1")
    assert warm.validate(f/"sft420/adapter")==warm.PARENT
    with pytest.raises(ValueError):
        warm.validate(f/"neutral420/adapter")

def test_teacher_switch(monkeypatch):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w=torch.nn.Parameter(torch.ones(3))
            self.peft_config={"snapshot":None}
            self.active_adapter="default"
        def set_adapter(self,name):
            self.active_adapter=name
            self.w.requires_grad_(name=="default")
    model=Model()
    def forward(m,p,s):
        assert m.active_adapter=="snapshot" and not torch.is_grad_enabled()
        assert not m.w.requires_grad
        return p+s
    monkeypatch.setattr(warm.op,"logits",forward)
    assert train.frozen(model,[5],[7])==[5,7]
    assert model.active_adapter=="default" and model.w.requires_grad
    with pytest.raises(TypeError):
        train.frozen(model,[1],None)
    assert model.active_adapter=="default" and model.w.requires_grad
