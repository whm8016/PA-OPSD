"""Exercise the queue only, with no GPU, API, real mutex, or process."""
import contextlib
import pytest
from scripts.experiments.correction22 import slot, dump, read, sha


@pytest.mark.parametrize("mode,cmd,name,extra",[
    ("desk","run","mix_fit52",()),
    ("desk","run","relation_fit51",("extra",)),
    ("desk","run","revisit_fit51",("relation_smoke51",)),
    ("desk","run","revisit_fit51",()),
    ("desk","run","experience_fit51",()),
    ("grow","run","grow_fit51",("growplan01/../foo",)),
    ("grow","run","grow_fit51",()),
    ("grow","run","probe_fit51",("growplan01",)),
    ("grow","train","grow_fit51",("growplan01",)),
    ("other","run","probe_fit51",()),
])
def test_reject(mode,cmd,name,extra):
    with pytest.raises(AssertionError):
        slot.check(mode,cmd,name,extra)


@pytest.mark.parametrize("fault",["ready","failure","exists","lost_race","timeout"])
def test_single_turn(tmp_path,monkeypatch,fault):
    job=tmp_path/"revisit_fit51"
    track=tmp_path/"slot11"
    steps=[]
    @contextlib.contextmanager
    def available(log):
        assert log==track/"wait.log"
        steps.append("waiting")
        if fault=="timeout":raise TimeoutError("busy")
        if fault=="lost_race":job.mkdir()
        steps.append("enter")
        try:yield ["FAKE"]
        finally:steps.append("leave")
    def stage(p,extra):
        assert p==job and extra=="relation_fit51" and steps[-1]=="enter"
        p.mkdir()
        steps.append("stage")
    def forward(p):
        steps.append("forward")
        dump(p/"local_launch.json",{})
        if fault=="failure":raise ValueError("simulated")
    def verify(p):
        steps.append("verify")
        dump(p/"verified.json",dict(forward=128,api=0,steps=0))
        dump(p/"review.json",dict(summary=sha(p/"verified.json")))
    monkeypatch.setattr(slot,"R",tmp_path)
    monkeypatch.setattr(slot,"hidden",lambda:None)
    monkeypatch.setattr(slot.shared,"available",available)
    monkeypatch.setattr(slot.desk,"together",stage)
    monkeypatch.setattr(slot.desk,"run_child",forward)
    monkeypatch.setattr(slot.desk,"verify",verify)
    cmd=("slot11","desk","run","revisit_fit51","relation_fit51")
    if fault=="exists":job.mkdir()
    if fault=="ready":
        slot.run(*cmd)
        assert steps==["waiting","enter","stage","forward","verify","leave"]
        assert read(track/"done.json")["review"]==sha(job/"review.json")
        assert not (track/"failed.json").exists()
    else:
        error={"timeout":TimeoutError,"failure":ValueError}.get(fault,AssertionError)
        with pytest.raises(error):slot.run(*cmd)
        assert read(track/"failed.json")["launched"]==(fault=="failure")
        assert not (track/"done.json").exists()
        assert steps=={"exists":[],"lost_race":["waiting","enter","leave"],
                       "timeout":["waiting"],"failure":["waiting","enter","stage","forward","leave"]}[fault]
