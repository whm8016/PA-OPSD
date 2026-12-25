import copy
import math
from types import SimpleNamespace

import pytest
from scripts.experiments.main24 import HERE,G,J,R,OLD,read,rows,sha
from scripts.experiments.main24 import attest,finish


def test_old_demos_exact():
    path=G/"rawce_fit01"
    assert sha(path/"payload/dev.jsonl")==sha(OLD/"payload/dev.jsonl")
    inputs=rows(path/"payload/fit.jsonl")
    old=rows(OLD/"payload/fit.jsonl")
    ce=rows(path/"result/rollouts.jsonl")
    mix=rows(OLD/"result/rollouts.jsonl")
    assert len(inputs)==len(old)==len(ce)==len(mix)==128
    for u,v,w,z in zip(inputs,old,ce,mix,strict=True):
        assert all(u[k]==v[k] for k in ("public","id","content","prediction"))
        assert w["id"]==z["id"]==v["id"]
        assert w["tokens"]==z["gold"] and w["prompt"]==z["prompt"]
        assert w["keep"]==z["keep"]==[1]*len(w["tokens"])
    assert sum(len(v["tokens"]) for v in ce)==22570


def test_student_teacher_switch_ratios():
    path=R/"technical03"
    receipt=read(path/"verified.json")
    assert receipt["synthetic"] and not receipt["gpu"]
    assert all(a["changed"]==392 and not a["teacher_changed"] and a["reload"]
               for a in receipt["arms"].values())
    packages={arm:rows(path/arm/"rollouts.jsonl") for arm in receipt["arms"]}
    for new,old in [("equal","control"),("local","feedback")]:
        info=[attest.ratios(x,y,new) for x,y in zip(packages[new],packages[old],strict=True)]
        assert all(len(e["ratios"])==(2 if new=="equal" else int(e["hit"])) for e in info)
        assert all(r["error"]<1e-4 for v in info for r in v["ratios"])
    broken=copy.deepcopy(packages["local"][0])
    broken["kl_gradient"][0]=.003
    with pytest.raises(AssertionError):
        attest.ratios(broken,packages["feedback"][0],"local")


def test_first_eight_and_reference_evidence():
    facts=read(R/"evidence01/verified.json")
    assert facts["citations"]["M2"]["all_visible"]==125
    assert facts["citations"]["M2"]["visible_H"]==58
    assert math.isclose(facts["grad"]["old_grad"],read(R/"origin01/verified.json")["old_grad_share"])
    a=read(R/"material01/verified.json")["sources"]
    assert a["replaced"]["reference"]["ce"]==1 and a["fallback"]["reference"]["ce"]==10
    assert a["all"]["exact"]==128 and a["all"]["math"]==69


def test_queue_guard():
    class Mock:
        def __init__(self,gpu=finish.UUID,active="",wait=""):
            self.gpu=gpu
            self.ship=SimpleNamespace(identity=lambda:"",ssh=lambda line:
                f"{gpu}, 0, 0" if "query-gpu=uuid" in line else active)
            self.queue=lambda:wait
    assert finish.snapshot(Mock())["idle"]
    for pair in [dict(active="123"),dict(wait="pending")]:
        assert not finish.snapshot(Mock(**pair))["idle"]
    with pytest.raises(AssertionError):
        finish.snapshot(Mock(gpu="wrong"))


def test_no_unused_cli_import_errors():
    for source in HERE.glob("*.py"):
        compile(source.read_text("utf8"),str(source),"exec")
