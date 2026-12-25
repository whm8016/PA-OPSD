"""Offline safeguards for the additional 2026-12-20 controls."""
import math
from pathlib import Path
from unittest.mock import patch
import pytest
import numpy as np
from scripts.experiments.tutor_loss20 import R, DEV, P, rows, read, sha
from scripts.experiments.tutor_loss20.repeat import edited, validate
from scripts.experiments.tutor_loss20.placement import exposure, first_divergence
from scripts.experiments.tutor_transfer20.order import collect
from scripts.experiments.tutor_transfer20 import ARM
from scripts.experiments.tutor_transfer20.__main__ import arm_meta
from scripts.experiments.tutor_transfer20.compare import paired
from scripts.experiments.tutor_loss20.dashboard import math_measures


def test_seed_change_only():
    cfg=[validate(R/(k+"_smoke01")) for k in ("r0","r1")]
    assert cfg[0]["sha"]==cfg[1]["sha"]
    assert [v["method"] for v in cfg]==["forward3","forward"]
    assert all(v["init_seed"]==42 and v["seed"]==314 for v in cfg)
    assert edited("original.py").replace("torch.manual_seed(314 + i)","torch.manual_seed(42 + i)")==(
        P/"learn.py").read_text("utf8")
    assert "seed=torch.initial_seed()" in edited("learn.py")
    assert "torch.manual_seed(42)" in edited("gpu.py")


def test_same_prefix_includes_first_divergent_decision():
    assert first_divergence([1,2,3],[1,2,4,8])==2
    assert first_divergence([1,2],[1,2])==2
    assert first_divergence([2],[1,2])==0
    assert exposure([1,3,4],[0,2])==dict(n=2,norm=5.,fraction=5/8)
    with pytest.raises(AssertionError):exposure([1],[0,0])


def test_slot_is_not_a_valid_counterfactual_control():
    fit,train=collect(P/"fit.jsonl")
    data,dev=collect(DEV)
    assert (train["first"]["right"],dev["first"]["right"])==(127,133)
    assert train["mixed"]==train["mixed_in_blocks"]==93
    assert dev["mixed"]==dev["mixed_in_blocks"]==110
    assert dev["any_right"]==134 and dev["first"]["mixed"]==1
    assert all(t["order"]=="".join(sorted(t["order"])) for t in fit+data)


def test_correct_source_and_identity():
    meta=arm_meta("b0")
    assert meta["sha"]==read(ARM["b0"]/"verified.json")["student"]
    assert meta["sha"]!=arm_meta("sft")["sha"]
    assert meta["verified"]==sha(ARM["b0"]/"verified.json")


def test_label_orthogonality():
    m=math_measures({"main":"E","disclosure":"c"})
    assert m["E"]==m["full"]==1 and m["D"]==0 and m["P"]==0
    assert math_measures({"main":"P","disclosure":"f"})["part"]==1
    assert math_measures({"main":"D","disclosure":"w"})["wrong_answer"]==1
