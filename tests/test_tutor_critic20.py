"""Real archived inputs and synthetic, differentiable checks. No model loading."""
import math
import torch
import pytest
from scripts.experiments.tutor_critic20 import R, ARMS, LOSSES, read, rows, sha
from scripts.experiments.tutor_critic20.panel import inputs
from scripts.experiments.tutor_critic20.measure import paired, results, agreement
from scripts.experiments.tutor_critic20.pressure import fields, readout
from scripts.experiments.tutor_loss20.carry import merge


def test_same_positions_and_sources():
    data=inputs()
    p=R/"panel01"
    f=p/"panel_before_open_review.jsonl"
    assert read(p/"verified.json")["panel"]==sha(f) and data==rows(f)
    assert len(data)==128 and len({x["cluster"] for x in data})==53
    assert sum(x["label"]=="wrong" for x in data)==37
    assert sum(x["label"]=="right" for x in data)==73
    assert sum(x["dk"] for x in data)==74
    assert sum(len(x["locations"])>1 for x in data)==2
    assert all(len(x["prompts"]["generic"])==len(x["prompts"]["clue"]) for x in data)
    assert not any(x["in_first"] for x in data)
    assert sum(x["label"]=="wrong" and x["in_op"] for x in data)==3


def test_detached_derivatives_and_direction():
    gen=torch.Generator().manual_seed(119)
    student=torch.randn(2,97,generator=gen)
    teacher=torch.randn(2,97,generator=gen)
    teacher[0,7]+=19.
    ix=[7,33]
    ans=readout(student,teacher,ix,True)
    assert set(ans["checked"])==set(LOSSES)
    assert ans["entropy"][0]<.8<ans["entropy"][1]
    _,_,_,grads=fields(student,teacher)
    def logp(a):
        return a.log_softmax(-1)[range(2),ix].sum().item()
    for k,g in grads.items():
        eps=1e-4
        s=student.double()
        fd=(logp(s-eps*g.double())-logp(s+eps*g.double()))/(2*eps)
        assert abs(ans["gradient"][k]["joint_direction"]-fd)<.000001
    assert torch.equal(grads["reverse"][0],grads["entropy"][0])
    assert not torch.equal(grads["reverse"][1],grads["entropy"][1])
    with pytest.raises(AssertionError):
        fields(student.requires_grad_(True),teacher)


def test_alias_and_wrong_prefix():
    s=torch.randn(1,51,generator=torch.Generator().manual_seed(30))
    wk=readout(s,s,[3],True)
    x=dict(id="x",index=0,prompts={k:[1,3] for k in ARMS},locations=[0],seq=[3],q="1",cluster="a",
           kind="op",label="wrong",strict=True,in_first=True,in_op=True,own=False,dk=False)
    data={k:dict(source="public") for k in ARMS}
    data["public"].update(mean_log=wk["teacher"][0],logp=wk["teacher"],position=wk)
    z=dict(id="x",index=0,locations=[0],target=[3],values=data)
    t=agreement(z,x)
    assert t["scores"]["joint"]==t["scores"]["public"]
    x["prompts"]["dk"]=[1,2,3]
    with pytest.raises(AssertionError):agreement(z,x)
    x["prompts"]["dk"]=[1,3]
    z["target"]=[4]
    with pytest.raises(AssertionError):agreement(z,x)


def test_pair_people_and_cluster():
    t=paired([.05,.05,0,-.02],["u","u","u","v"])
    assert math.isclose(t["pp"],.02)
    assert t["n"]==4 and t["clusters"]==2 and t["flat"]==1
    assert abs(t["ci"][0]+.02)<1e-10 and t["ci"][1]>.03


def test_signed_full_denominator_and_missing():
    data=rows(R/"panel01/panel_before_open_review.jsonl")
    for x in data:
        x["own"]=False
        x["scores"]={k:dict(p=.1,high_entropy=0,**{v:0 for v in LOSSES}) for k in ARMS}
        if x["label"]=="wrong":
            x["scores"]["clue"].update(p=.05,reverse=-1.,forward=.003)
        if not x["locations"]:
            x["scores"]={k:None for k in ARMS}
    r=results(data)["groups"]
    assert r["wrong"]["by_arm"]["clue"]["gradient"]["reverse"]["disagree_fkl"]==37
    assert math.isclose(r["all_signed"]["contrasts"]["clue-generic"]["pp"],5*37/128)
    assert r["wrong"]["contrasts"]["clue-generic"]["down"]==37
    assert r["all_signed"]["contrasts"]["clue-generic"]["up"]==37


def test_history_carry_no_leak_across_people_or_changed_records():
    r=dict(index=1,key="a",qid=2,num=5,sentence="你做对了",prior=[0],same=[])
    q=dict(r,key="b",index=2)
    x=dict(q,quote="做对",code="C")
    new,old=merge([r,q],[[x]])
    assert len(new)==len(old)==1 and new[0]["key"]=="a" and old[0]["key"]=="b"
    with pytest.raises(AssertionError):merge([r,q],[[x],[dict(x,code="N")]])
    with pytest.raises(AssertionError):merge([r,q],[[dict(x,prior=[1])]])
