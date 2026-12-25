"""Exercise the original locked shell generator offline. There is no SSH or SCP in this test."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts.experiments.correction22 import shared
from scripts.experiments.correction22.retained import match,cut_direction,summarize

UUID="GPU-7dfe642e-b57d-547e-9e0b-832ac2ca5239"


def test_original_wait_card_wrapper(tmp_path,monkeypatch):
    m=shared.ship
    calls=[]
    monkeypatch.setattr(m,"WHERE","opsd-bupt/runs/unittest")
    monkeypatch.setattr(m,"identity",lambda:"assert_identity; ")
    monkeypatch.setattr(m,"ssh",lambda text:calls.append(text) or "offline")
    monkeypatch.setattr(m,"scp",lambda source,dest:calls.append((source,dest)))
    sample=tmp_path/"experience_smoke22"
    payload=sample/"payload"
    payload.mkdir(parents=True)
    (payload/"gpu.py").write_text("pass","utf8")
    cmd=shared.command(SimpleNamespace(PY="python",MODEL="model"),"adapter",UUID)
    dest=shared.queue_launch(sample,payload,cmd,61,wait_card=UUID)
    assert len(calls)==3 and dest=="opsd-bupt/runs/unittest/experience_smoke22"
    body=(payload/"launch.sh").read_text("utf8")
    shared.check_script(body,UUID)
    assert "python -B -u gpu.py model adapter" in body
    assert body.count("flock ")==3 and "timeout -k 30s 61s env " in body
    assert "AUTO_POWEROFF=0" in body and "shutdown" not in body
    for wrong in (body.replace("flock -w 120 7",""),body.replace(".math_teacher_1218.lock",".math_teacher_1218_"+UUID+".lock")):
        with pytest.raises((AssertionError,ValueError)):
            shared.check_script(wrong,UUID)


def test_no_training_in_forward_line():
    cfg=dict(arm="experience",uuid=UUID,smoke=True)
    shared.validate("experience_smoke03",cfg,UUID)
    for s in ("mix_fit02","../experience_smoke03","experience_fit03","other_smoke01","experience_smoke1;"):
        with pytest.raises(AssertionError):shared.validate(s,cfg,UUID)
    with pytest.raises(AssertionError):shared.validate("experience_smoke03",dict(cfg,arm="joint"),UUID)
    with pytest.raises(AssertionError):shared.validate("experience_smoke03",dict(cfg,uuid="other"),UUID)


def test_no_assumed_learning_from_local_logit():
    r=dict(arm="ce",i=1,k=8,a=500,b=501,at_step=-2.5,step=1,kind="数学",ce=8,kl=0,
           toward="new",teacher=-3.,inside=False)
    event=dict(i=1,k=8,a=500,b=501,sources=["ce"],margins=dict(base=-2.5,ce=-3.5))
    k=match(r,event)
    assert k["change"]==-1 and k["first_gap"]==0 and not k["lost"]
    stats=summarize([k])
    assert stats["paired"]=={"new_down":1} and not stats["end_preferred"]
    for mod in [dict(k=7),dict(i=2),dict(sources=["mix"]),dict(a=501,b=500)]:
        with pytest.raises(AssertionError):match(r,dict(event,**mod))


def test_direction_gate():
    raw=dict(reverse_mix=False,uncertain_mix=True,positive_mix=False,kl=.00002,reverse_kl=False,ce=.001)
    assert cut_direction("ce",raw)=="new"
    assert cut_direction("kl",raw)=="new"
    assert cut_direction("kl",raw,.00003)=="unclear"
    assert cut_direction("mix",raw)=="unclear"
    with pytest.raises(AssertionError):cut_direction("mix",dict(raw,positive_mix=True))
