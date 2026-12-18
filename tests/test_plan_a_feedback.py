"""CPU tensors and archived inputs only. No training or model generation."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.experiments.study_cards.plan_a import reward as r
from scripts.experiments.study_cards.plan_a import train as t

ROOT = Path("outputs/pa_opsd/plan_a_20261215_r1/inputs")


def test_no_train_without_previous():
    for arm in t.ARMS:
        with pytest.raises(ValueError, match="Missing"):
            t.validate_mode(SimpleNamespace(arm=arm, mode="formal", previous=None), {})
    with pytest.raises(ValueError, match="Missing"):
        t.validate_mode(SimpleNamespace(arm="grpo", mode="smoke", previous=None), {})


def test_reward():
    axes = {k: 1.0 for k in r.AXES}
    assert r.combine(axes) == 1
    assert r.combine(dict(axes, valid=0)) == 0
    assert r.combine(dict(axes, history=0)) == 0.75
    assert (
        r.judge(None, None, {"public": [{}, {"content": ""}]}, "", True)["reward"] == 0
    )
    assert (
        r.judge(None, None, {"public": [{}, {"content": ""}]}, "x", False)["reward"]
        == 0
    )
    assert r.relative([0.5] * 4) == [0] * 4
    a = r.relative([0, 0.3, 0.6, 1])
    assert a[0] < a[1] < 0 < a[2] < a[3] and abs(sum(a)) < 1e-6
    assert max(r.relative([0.7, 0.7, 0.7, 0.701])) < 0.02
    with pytest.raises(ValueError):
        r.relative([1, 1, 1, float("nan")])


def test_policy_gradient():
    for sign in (1.0, -1.0):
        x = torch.zeros((3, 5), requires_grad=True)
        ref = x.detach().clone().requires_grad_()
        old = x.detach().log_softmax(-1)[:, 0].requires_grad_()
        tokens = [2, 4, 3]
        loss, stats = r.objective(x, ref, tokens, old, sign)
        loss.backward()
        assert ref.grad is old.grad is None
        assert stats["kl"] == 0 and stats["clip_fraction"] == 0
        expected = (x.detach().softmax(-1) - torch.eye(5)[tokens]) * sign / 3
        torch.testing.assert_close(x.grad, expected)
    with pytest.raises(ValueError):
        r.objective(x, ref, tokens, old[:-1], 1.0)


def test_clipping_and_kl():
    x = torch.zeros((1, 5), requires_grad=True)
    frozen = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]], requires_grad=True)
    loss, stats = r.objective(x, frozen, [0], [-3.0], 1.0)
    assert stats["clip_fraction"] == 1 and stats["policy"] == pytest.approx(-1.2)
    assert stats["kl"] > 0
    loss.backward()
    assert frozen.grad is None and x.grad.norm() > 0


def test_ce_and_kl():
    x = torch.zeros((10, 5), requires_grad=True)
    y = torch.arange(50, dtype=torch.float).reshape(10, 5).requires_grad_()
    t.loss_for(x, y, {"tokens": [1] * 10}, "vanilla").backward()
    assert y.grad is None
    torch.testing.assert_close(x.grad[0], x.grad[8] * 3)
    x.grad = None
    t.loss_for(x, None, {"tokens": [1] * 10}, "sft").backward()
    assert (x.grad[:, 1] < 0).all()
    torch.testing.assert_close(x.grad[0], x.grad[9])


def test_shift():
    class Spy:
        def parameters(self):
            return iter([torch.empty(1)])

        def __call__(self, input_ids, logits_to_keep, use_cache):
            assert input_ids.tolist() == [[9, 8, 7, 4, 5]] and logits_to_keep == 3
            return SimpleNamespace(logits=torch.zeros((1, 3, 10)))

    assert t.op.logits(Spy(), [9, 8, 7], [4, 5, 6]).shape == (3, 10)


@pytest.mark.skipif(not ROOT.exists(), reason="local panel")
def test_real_panel():
    rows, dev = t.load(ROOT, "grpo")
    assert len(rows) == 128 and len(dev) == 140
    assert all(
        set(x) == {"id", "public", "prediction", "math_step", "reference"} for x in rows
    )
    assert all(set(x) == {"id", "public", "prediction"} for x in dev)
    for arm in ("epi", "sft", "fixed", "vanilla"):
        other, _ = t.load(ROOT, arm)
        assert [x["public"] for x in rows] == [x["public"] for x in other]
    epi, _ = t.load(ROOT, "epi")
    large, _ = t.load(ROOT, "epi420")
    index = {x["id"]: x for x in large}
    shared = [x for x in epi if x["id"] in index]
    assert len(shared) == 96 and all(x == index[x["id"]] for x in shared)
    van, _ = t.load(ROOT, "vanilla")
    assert all(
        "数学联系" not in x["teacher"][1]["content"].split("教师备课")[-1] for x in van
    )
    assert all(
        x["math_step"] in y["teacher"][1]["content"]
        for x, y in zip(rows, van, strict=True)
    )
    assert all(x["public"] != x["teacher"] for x in epi + van)
    assert all(x["teacher"] != y["teacher"] for x, y in zip(epi, van, strict=True))


def test_grpo_masks():
    def entry(reason, v):
        return {"reason": reason, "reward": v, "probs": {"valid": v}}

    full = entry("rated", 0.8)
    partial = entry("truncated", 0.0)
    group = r.assign([full.copy()] + [partial.copy() for _ in range(3)])
    assert not any(x["in_loss"] for x in group)
    low = r.assign([entry("rated", v) for v in (0.1, 0.2, 0.3, 0.4)])
    assert not any(x["advantage"] for x in low)
    mixed = r.assign(
        [full.copy(), entry("invalid_divisor", 0.0), partial.copy(), partial.copy()]
    )
    assert [x["advantage"] for x in mixed] == [1.0, -1.0, 0.0, 0.0]


def test_numeric_consistency():
    pub = [{}, {"content": "两数相除，商是9，余数是7，则被除数最小是．"}]
    assert r.impossible_divisor(pub, "设除数为x，我们先考虑x = 1的情况。")
    assert not r.impossible_divisor(pub, "除数是8。")
    assert not r.impossible_divisor(pub, "除数是1的想法不对。")
    assert r.false_equality("165米/10米/分钟=165分钟。")
    assert not r.false_equality("1650米/10米/分钟=165分钟。")
    assert r.false_equality("2×3=9。")
    assert not r.false_equality("1+2×3=7。")
