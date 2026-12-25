"""CPU-only data, causality and dispatch checks. No connection or credentials."""
import json
from types import SimpleNamespace
import pytest
from scripts.experiments.expert21 import MODEL, EOS, REF, engine, encode, job, material, parts, prompt, read
from scripts.experiments.expert21.call import submit
from scripts.experiments.expert21.pack import ARMS, backup, combine, parse, target


@pytest.fixture(scope="module")
def data():
    return material()


def answer(t, **kw):
    values=dict(kind="修改",at=1,quote=t["parts"][0]["text"][:4],why="矛盾",first="请回忆一下公式。",rest="你能列出算式吗？")
    return dict(finish_reason="stop",message=dict(content=json.dumps(dict(values,**kw),ensure_ascii=False)))


def test_public_only(data):
    assert len(data)==128
    for i,r in enumerate(data):
        x,d,n,y=r
        t=job(i,r)
        m=t["messages"][1]["content"]
        assert m.startswith(x["public"][1]["content"].removesuffix("请直接写教学反馈。"))
        hidden={**x,"teacher":"private","content":"secret"}
        assert t==job(i,(hidden,d,n,{"content":"spoiler"}))
        assert x["id"] not in m and x["prediction"] in m
        assert prompt(x["public"])==d["prompt"]
        assert t["active"]==n["used"]
        assert "".join(p["text"] for p in t["parts"])==d["content"][4:]
        for p in t["parts"][:t["last"]]:
            s=engine().decode(d["tokens"][:p["k"]])
            assert s==d["content"][:p["start"]]
            assert set(REF.findall(s))<=set(t["old"])


def test_errors_continue_without_retry(data,tmp_path):
    t=job(0,data[0])
    hits=[]
    def broken(**args):
        hits.append(args)
        raise ValueError("simulate")
    fake=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=broken)))
    assert not submit(fake,t,tmp_path) and not submit(fake,t,tmp_path)
    assert len(hits)==1 and read(tmp_path/"000.error")["typ"]=="ValueError"
    assert read(tmp_path/"000.claim")["messages"]==t["messages"]
    assert hits[0]["model"]==MODEL


@pytest.mark.parametrize("kwargs",[
    dict(at=False),dict(at=-1),dict(at=21),dict(kind="yes"),dict(first=""),
    dict(first="[7777]你做得很好！"),dict(rest="第999题"),dict(first="<|im_end|>"),
    dict(rest="question_11-image_0"),dict(first="小同学，你好。"),
])
def test_reject(data,kwargs):
    t=job(0,data[0])
    assert parse(answer(t,**kwargs),t)[0] is None


def test_refusal_and_cut(data):
    t=job(0,data[0])
    v,_=parse(answer(t,quote="某条不存在的引文"),t)
    assert not v["bound"]
    with pytest.raises(AssertionError): combine(data[0],t,v,"C")
    for reason in ("length","content_filter"):
        assert parse(dict(answer(t),finish_reason=reason),t)==(None,reason)
    assert parse(dict(finish_reason="stop",message=dict(content="{")),t)==(None,"syntax")
    b=combine(data[0],t,None,"X")
    assert all(z==backup(data[0]) for z in b.values())
    z=combine(data[0],t,v,"O")
    assert z["full"]==z["fallback"]==z["first"]!=z["oec"]


def test_supervision(data):
    for i,r in enumerate(data):
        x,d,n,y=r
        t=job(i,r)
        cut=t["parts"][t["last"]-1]
        h=cut["k"]
        v,_=parse(answer(t,at=t["last"],quote=cut["text"].strip()),t)
        if not v["bound"]: continue
        b=combine(r,t,v,"C")
        assert set(b)==set(ARMS)
        assert b["oec"]==b["full"]
        assert b["first"]["gold"]==b["full"]["gold"]
        assert b["full"]["gold"][:h]==d["tokens"][:h]
        assert b["first"]["keep"][:h]==[0]*h
        assert b["first"]["keep"][h]==1 and b["first"]["keep"][-1]==0
        assert b["full"]["keep"]==[0]*h+[1]*(len(b["full"]["gold"])-h)
        assert b["fallback"]["gold"]==encode(y["content"])+[EOS]
        assert b["fallback"]["keep"]==[1]*len(b["fallback"]["gold"])
        assert [u for u,k in zip(b["first"]["gold"],b["first"]["keep"]) if k]==encode(v["first"])
        for z in b.values():
            assert z["gold"][-1]==EOS and z["public"]==x["public"]
            assert engine().decode(z["gold"])==z["content"]
            assert sum(z["keep"])>0


def test_causal_shift(data):
    import torch
    # Prediction for action[0] is the last retained student's position, never action[0] itself.
    x=data[4]
    t=job(4,x)
    v,_=parse(answer(t),t)
    for short in (True,False):
        z=target(x,t,v,short)
        keep=torch.tensor(z["keep"],dtype=torch.float32)
        n=len(keep)
        start=len(x[1]["prompt"])
        scores=torch.zeros((start+n,11),requires_grad=True)
        y=torch.tensor(z["gold"])%11
        per=torch.nn.functional.cross_entropy(scores[start-1:start+n-1],y,reduction="none")
        loss=(per*keep).sum()/keep.sum()
        loss.backward()
        assert scores.grad.abs().sum(-1).nonzero().flatten().tolist()==(
            keep.nonzero().flatten()+start-1).tolist()
        assert scores.grad[-1].abs().sum()==0 and torch.allclose(loss.detach(),torch.log(torch.tensor(11.)))


def test_frozen_demo_targets(data):
    from scripts.experiments.expert21 import DK, rows
    gold=rows(DK/"demo01/result/rollouts.jsonl")
    assert len(gold)==128
    for x,r in zip(gold,data,strict=True):
        y=backup(r)
        assert x["id"]==y["id"] and x["tokens"]==y["gold"]


def test_actual_loss_function(data):
    """Use the actual CE function with synthetic logits on CPU. No model is instantiated."""
    import torch, sys, runpy
    from unittest.mock import patch
    with patch.dict(sys.modules,{"original":SimpleNamespace()}):
        masked=runpy.run_path("scripts/experiments/paper21/train_ce.py")["masked"]
    for i in (0,4,31):
        row=data[i]
        task=job(i,row)
        at=min(3,task["last"])
        v,_=parse(answer(task,at=at,quote=task["parts"][at-1]["text"].strip()),task)
        assert v["bound"]
        for arm,s in combine(row,task,v,"C").items():
            seq=torch.tensor(s["gold"])%13
            keep=torch.tensor(s["keep"])
            logits=torch.zeros((len(seq),13),requires_grad=True)
            value=masked(logits,seq,keep)
            value.backward()
            analytical=(1/13-torch.nn.functional.one_hot(seq,num_classes=13).float())*keep[:,None]/keep.sum()
            assert torch.allclose(logits.grad,analytical,atol=1e-7)
            assert not logits.grad[keep==0].any()
