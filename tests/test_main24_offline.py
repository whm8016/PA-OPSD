"""Only archived predictions and synthetic flag patterns. No generation or scoring calls."""
import copy
import pytest

from scripts.experiments.main24 import DEV,FIT,G,J,OLD,R,rows,read
from scripts.experiments.main24 import baseline,fast,readout
from scripts.experiments.dk_joint42.history import archive


def test_original_three():
    data=baseline.retrieval()
    assert list(data)==["M0","M1","M2"]
    info=read(baseline.DEST/"verified.json")
    total=baseline.counts(data["M2"])
    assert total["n"]==140 and total["text"]==86 and total["counts"]["M"]==34
    assert total["counts"]["cites"]==126 and total["counts"]["outside"]==1
    assert baseline.interval(data["M2"],data["M1"])==info["pairs"]["M2_M1"]["local"]
    assert info["pairs"]["M2_M1"]["content"]["mean"]==pytest.approx(.03035714285714286)


def test_rebuild_group_blinding():
    answer=rows(OLD/"result/responses.jsonl")
    entries,mask,detail=readout.pack(rows(DEV),dict(a=answer,b=answer),archive(True))
    assert len(entries)==140 and len(detail)==280
    assert all(len(x["answers"])==1 for x in entries)
    assert all(m["a"]==m["b"]==0 for m in mask.values())
    assert [x["visible"] for x in detail if x["arm"]=="a"]==[
        x["b"]["detail"]["visible"] for x in rows(G/"pair05/answers.jsonl")]
    assert sum(v["image"] for v in entries)==54
    assert sum("小同学" in v["answers"][0] for v in entries)>10


def test_experience_blinding_and_gate():
    # Check every real public card. Blank fixtures stand for the no-difference null.
    fit=rows(FIT)
    a=[dict(id=x["id"],content="",tokens=[]) for x in fit]
    views,mask,detail=readout.pack(fit,{k:a for k in fast.ORDER},archive(False))
    assert len(views)==128 and sum(v["image"] for v in views)==46
    assert len(detail)==384 and all(x["empty"] for x in detail)
    cases=[]
    for x,v in zip(views,detail[::3],strict=True):
        code="I" if x["image"] else "W"
        cases.append(dict(x,code=code,local=baseline.record(code,v)))
    z=readout.fast_gate({k:cases for k in fast.ORDER})
    assert not z["inherited"] and not z["eligible_for_confirmation"]
    assert z["failed"]==["public_grounded","general_grounded"]
    assert z["summary"]["primary"]["n"]==74
    assert z["summary"]["off"]["n"]==41
    assert z["summary"]["primary"]["relative_to"]["general"]["grounded"]["simultaneous"]==[0.,0.]
    # A constructed effect can only qualify for confirmation. Never automatic inheritance.
    synthetic=copy.deepcopy(cases)
    for x,v,h in zip(synthetic,detail[::3],rows(fast.LOCKED/"review.jsonl"),strict=True):
        if h["cross"] and h["triggered"]:
            x["code"]+="L"
            x["local"]=baseline.record(x["code"],v)
    score=readout.fast_gate(dict(lesson=synthetic,general=cases,public=cases))
    assert score["eligible_for_confirmation"] and not score["inherited"]
    assert score["summary"]["primary"]["relative_to"]["general"]["grounded"]["simultaneous"]==[1.,1.]


def test_no_ambiguous_marks():
    for k in ["W","P","MKH","UL","PDLB"]:
        readout.legal(k,False)
    readout.legal("IB",True)
    for k in ["","PM","PMW","PZ","PHH","I"]:
        with pytest.raises(AssertionError):
            readout.legal(k,False)
