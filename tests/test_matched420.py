"""Matched 420 protocol regression tests. No calls to judges or GPU."""

import json
from pathlib import Path

import pytest
import torch

from scripts.experiments.study_cards.matched420 import prepare as m
from scripts.experiments.study_cards.plan_a import train as t

ROOT = Path("outputs/pa_opsd/matched420_bupt_20261215_r1/panel01/inputs")


def test_real_panels():
    sft, dev = t.load(ROOT, "sft420")
    main, same = t.load(ROOT, "neutral420")
    old, prior = t.load(m.INPUTS, "epi420")
    assert dev == same == prior and len(dev) == 140
    assert len(sft) == len(main) == len(old) == 420
    labels = {
        r["sample_id"]: m.data.assistant_target(r)["content"]
        for r in m.data.read_jsonl(m.SOURCE / "sft_memory_first.jsonl")
    }
    rev = {r["id"]: r for r in m.data.read_jsonl(m.INPUTS / "review420.jsonl")}
    affected = 0
    for x, y, z in zip(sft, main, old, strict=True):
        assert set(x) == {"id", "content", "public", "prediction"}
        assert x["content"] == labels[x["id"]]
        for k in ("id", "public", "prediction"):
            assert x[k] == y[k] == z[k]
        assert y == m.neutralize(z, rev[x["id"]])
        if y != z:
            assert y["teacher"][1]["content"] + m.BAN == z["teacher"][1]["content"]
            assert rev[x["id"]]["note"] == "-" and rev[x["id"]]["candidate"]
            affected += 1
    assert affected == 143


def test_pins(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"hashes": {}}))
    with pytest.raises(ValueError, match="Matched panel"):
        t.load(tmp_path, "sft420")
    with pytest.raises(ValueError, match="Panel hashes"):
        t.load(ROOT, "sft")


@pytest.mark.parametrize("arm", t.MATCHED)
def test_gradient(arm):
    logits = torch.linspace(-0.4, 0.8, 60).view(12, 5).requires_grad_()
    ref = torch.flip(logits.detach(), [1]).requires_grad_()
    y = [2, 3, 4, 1] * 3
    loss = t.loss_for(logits, ref, {"tokens": y}, arm)
    (loss / 4).backward()
    p = logits.detach().softmax(-1)
    if arm == "sft420":
        g = (p - torch.eye(5)[y]) / 12
    else:
        w = torch.tensor([3] * 8 + [1] * 4)
        g = (p - ref.detach().softmax(-1)) * w[:, None] / w.sum()
    assert ref.grad is None
    torch.testing.assert_close(logits.grad, g / 4, atol=1e-7, rtol=1e-5)
