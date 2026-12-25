"""Lightweight local execution of the actual step, including zero out-of-mask gradients."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
import pytest

from scripts.experiments.correction22 import ARMS,SRC,loss
from scripts.experiments.correction22.edit import digest

def remote(monkeypatch):
    monkeypatch.setitem(sys.modules,"loss",loss)
    s=importlib.util.spec_from_file_location("remote_edit_step",SRC/"learn.py")
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    return m

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=torch.nn.Module()
        self.proj.lora_A=torch.nn.ModuleDict({"default":torch.nn.Linear(8,8,bias=False)})
        self.register_buffer("fixed",self.proj.lora_A["default"].weight.detach().clone())
        self.active_adapter="default"

    def score(self,p,s,frozen):
        tokens=torch.tensor(p+s[:-1])
        x=torch.eye(8)[tokens].cumsum(0)[-len(s):]
        return x@(self.fixed if frozen else self.proj.lora_A["default"].weight)

@pytest.mark.parametrize("key",list(ARMS))
def test_update(monkeypatch,key,tmp_path):
    m=remote(monkeypatch)
    torch.manual_seed(22)
    net=Tiny()
    params=list(net.parameters())
    fixed=net.fixed.clone()
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
    s=[0,1,2,3,6]
    tok=SimpleNamespace(eos_token_id=6,decode=lambda a,**kw:"ok")
    class Mini:
        def __call__(self,text,**kw):return SimpleNamespace(input_ids=[0,4,5,1])
        eos_token_id=6
        def decode(self,tokens,**kw):return "ok"
    def ids(tok,msg):
        return {"visible":[1,2],"teacher":[1,2,3],"teacher|rule":[1,2,3,4]}[msg[0]["content"]]
    monkeypatch.setattr(m.op,"logits",lambda net,p,s:net.score(p,s,False))
    monkeypatch.setattr(m.op,"ids",ids)
    monkeypatch.setattr(m.tr,"frozen",lambda net,p,s:net.score(p,s,True))
    monkeypatch.setattr(m.bridge,"sample",lambda *a:[s[:]]*4)
    rows=[dict(i=i,id=str(i),public=[dict(content="visible")],teacher=[dict(content="teacher")],note="|",content="old") for i in range(4)]
    def exchange(out,n,batch,ps,ss,cfg,h):
        e=dict(a=7,b=2,why="rule",k=2,gold=[0,1,7,4,3,1],text="ok")
        return [dict(binding=digest([x["id"],p,y]),teacher=p+[3,4] if i in (1,3) else p+[3],review=str(i),
                edit=e if i in (1,3) else None,accepted=i in (1,3)) for i,(x,p,y) in enumerate(zip(batch,ps,ss))]
    monkeypatch.setattr(m,"exchange",exchange)
    cfg=dict(weights=ARMS[key],key=key,smoke=True)
    m.step(net,Mini(),rows,params,opt,tmp_path,cfg,1)
    steps=json.loads((tmp_path/"steps.jsonl").read_text("utf8"))
    recs=[json.loads(x) for x in (tmp_path/"rollouts.jsonl").read_text("utf8").splitlines()]
    assert steps["accepted"]==2 and steps["student_change"]>0 and steps["teacher_gradients"]==0
    assert torch.equal(fixed,net.fixed) and not torch.equal(fixed,params[0])
    for x in recs:
        if x["accepted"]:
            assert x["k"]==2 and x["kl_path"]==[0,1,2]
            if x["ce"]:assert x["ce"]["count"]==4 and x["ce"]["gradient"][:2]==[0.,0.]
            if x["kl"]:assert x["kl"]["count"]==1 and x["kl"]["gradient"][:2]==[0.,0.]
        else:
            assert x["k"]==0 and x["kl_path"]==s and x["gold"][-1]==6
        assert bool(x["ce"])==bool(ARMS[key][0]) and bool(x["kl"])==bool(ARMS[key][1])

def test_wire_rejects_modified_prompt(monkeypatch):
    from scripts.experiments.correction22.train import local_checks
    cfg={"key":"mix"}
    doc=dict(bind=digest(cfg),step=1,seed=42,stage="mix",student="a"*64,
              queries=[dict(id="u",i=i,prompt=[1]) for i in range(4)])
    db=[dict(id="u",public=[dict(role="system",content="a"),dict(role="user",content="b")])]*4
    with pytest.raises(AssertionError):local_checks(None,1,doc,db,cfg)

def test_raw_logit_tie():
    import torch
    p=torch.tensor([5.,5.75,1.33])
    q=torch.tensor([3.125,3.875,12.6])
    assert (p[1]-p[0]).item()==(q[1]-q[0]).item()==.75
