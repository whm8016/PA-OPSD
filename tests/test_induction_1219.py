import torch
import pytest
from scripts.experiments.opd_evolution_research.induction.gpu import objective
from scripts.experiments.opd_evolution_research.induction.audit import trace
from scripts.experiments.opd_evolution_research.induction.repair import masks, teacher
from scripts.experiments.opd_evolution_research.induction import PANEL, rows
from scripts.experiments.opd_evolution_research.induction.pool import allowed
from scripts.experiments.opd_evolution_research.induction.synthesis import (
    validate,
    distinct,
)


def test_no_bypass():
    x = dict(idx=2, image=False, cluster="a", prior=["z"])
    assert allowed(x, set(), set(), set())
    assert not allowed(x, {2}, set(), set())
    assert not allowed(x, set(), {"z"}, set())
    assert not allowed(x, set(), set(), {"a"})


def test_ce_mask():
    z = torch.randn(4, 8, requires_grad=True)
    y = torch.tensor([3, 4, 5, 1])
    l, w = objective(z, y, None, [0, 0, 1, 1], 1)
    l.backward()
    assert torch.allclose(l, torch.nn.functional.cross_entropy(z[2:], y[2:]))
    assert (z.grad[:2] == 0).all() and z.grad[2:].norm() > 0
    with pytest.raises(AssertionError):
        objective(z, y, None, [1, 1, 1, 0], 1)


@pytest.mark.parametrize("first", [1, 3])
def test_kl(first):
    z = torch.randn(11, 9, requires_grad=True)
    y = torch.arange(11) % 9
    ref = torch.randn_like(z)
    loss, w = objective(z, y, ref, None, first)
    loss.backward()
    assert torch.allclose(
        z.grad, (z.softmax(-1) - ref.softmax(-1)) * w[:, None], atol=1e-7
    )
    assert w[0] == first * w[-1] and w[8] == w[-1]
    with pytest.raises(AssertionError):
        objective(z, y, ref.requires_grad_(), None, 1)


def test_claim_praise():
    p = rows(PANEL / "dev.jsonl")[1]["public"]
    x = trace(p, "小同学，刚才那道[244]题你做得非常棒！")
    assert x["praise"] == [("244", "wrong")] and not x["explicit"]
    assert not trace(p, "你没有答对[244]。")["explicit"]
    assert trace(p, "之前做对的[244]。")["explicit"] == [("244", "wrong")]


def test_scopes():
    g = rows(PANEL / "sft420.jsonl")[0]
    n = rows(PANEL / "neutral420.jsonl")[0]
    assert "请用‘还记得" not in teacher(n, "no_opener")[1]["content"]
    assert "数学切入点" in teacher(n, "optional")[1]["content"]
    assert teacher(n, "original") == n["teacher"]
    assert "教师备课" not in teacher(n, "public")[1]["content"]
    a = masks(g)
    assert 0 in a["citation"] and a["citation"][-1] and 0 not in a["phrase"]


def test_stem():
    cs = [dict(cluster=c) for c in "aabc"]
    assert distinct([0, 1, 2, 3], cs, 9) == [0, 2, 3]
    c = dict(
        action="对比两个条件",
        condition="有冲突",
        error="缺失",
        difference="保留",
        bad=[0, 1, 2],
        good=[3],
    )
    c["except"] = "需要明确"
    assert validate(c, dict(selected=[0, 1, 2], contrast=[3]), cs) == "narrow"
