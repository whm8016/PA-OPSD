import pytest
import torch
from scripts.experiments.study_cards.citation_prefix.branch import (
    locate,
    backward,
    local_objective,
    digits,
)
from scripts.experiments.study_cards.citation_prefix.prepare import candidates
from scripts.experiments.study_cards.bridge_opd import loss_fn

D = digits(lambda x: [ord(x)])


def slot(text, choices):
    return locate(list(map(ord, text)), lambda a: "".join(map(chr, a)), D, choices)


@pytest.mark.parametrize("ending", ["1]很棒", "2]做错了", "3", "错误", "["])
def test_causal_split(ending):
    r = slot("还记得你在[56" + ending, {"561": 1, "562": 0, "563": 1})
    assert r == dict(
        k=8, open=6, lexical="还记得你在[", prefix="56", pos=[49, 51], neg=[50]
    )


def test_no_future():
    assert slot("之前[56", {"561": 1, "562": 0}) is None
    assert slot("之前[563", {"56": 1, "563": 0}) is None
    assert slot("之前[7", {"561": 1, "562": 0}) is None
    assert slot("现在[56]之前[57]", {"56": 1, "57": 0}) is None
    assert slot("之前没做对[56]", {"56": 1, "57": 0}) is None
    assert slot("之前[56]", {"56": 1, "57": 1}) is None
    assert slot("你在" + "啊" * 45 + "[56]", {"56": 1, "76": 0})["k"] == 48
    assert slot("你在" + "啊" * 46 + "[56]", {"56": 1, "76": 0}) is None


def test_shared_branch():
    # Branch 2 still permits a successful continuation.
    r = slot("之前[20]", {"23": 1, "20": 0, "31": 0, "44": 1})
    assert r["pos"] == [50, 52] and r["neg"] == [51] and r["prefix"] == ""
    with pytest.raises(ValueError):
        digits(lambda s: [1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("arm", ["teacher", "evidence"])
def test_exact_derivative(dtype, arm):
    torch.manual_seed(42)
    y = torch.randn(12, 20, dtype=dtype, requires_grad=True)
    ref = torch.randn_like(y)
    pos, neg = [2, 5], [1, 8, 9]
    r = dict(k=4, pos=pos, neg=neg)
    main = loss_fn(y, ref, "forward")
    loss, v = backward(y, ref, main, r, arm, 4)
    p = y.detach().float().softmax(-1)
    q = ref.float().softmax(-1)
    w = torch.tensor([3.0] * 8 + [1.0] * 4)
    base = (p - q) * (0.49 / 4) * (w / w.sum())[:, None]
    if arm == "evidence":
        z = p[4]
        base[4, pos + neg] += 0.01 / 4 * z[pos + neg] / z[pos + neg].sum()
        base[4, pos] -= 0.01 / 4 * z[pos] / z[pos].sum()
        assert max(v["pos_grad"]) < 0 < min(v["neg_grad"])
        assert (
            abs(v["loss"] + torch.log(z[pos].sum() / z[pos + neg].sum()).item()) < 2e-6
        )
    else:
        base[4] += (p[4] - q[4]) * 0.01 / 4
    torch.testing.assert_close(
        y.grad.float(), base, rtol=0.012, atol=3e-5 if dtype == torch.bfloat16 else 2e-8
    )
    assert not ref.requires_grad and ref.grad is None
    assert loss == pytest.approx(0.49 * main.item() + 0.01 * v["loss"], abs=1e-6)


def test_no_gate_and_teacher_freeze():
    y = torch.randn(5, 12, requires_grad=True)
    ref = torch.randn_like(y)
    main = loss_fn(y, ref, "forward")
    expected = torch.autograd.grad(0.125 * main, y, retain_graph=True)[0]
    _, a = backward(y, ref, main, None, "teacher", 4)
    assert a is None and torch.equal(expected, y.grad)
    with pytest.raises(ValueError):
        local_objective(y[0], ref[0].requires_grad_(), {}, "teacher")


def test_candidates():
    import json

    def q(i, ss, result):
        return f"[{i}]\n填空: 求积\n知识点: 乘法\n时间: 2021-01-01T00:00:0{ss}\n结果: {result}"

    current = q(24, 5, "错误")
    a, b, c, d = q(21, 1, "正确"), q(22, 2, "错误"), q(23, 3, "正确"), q(25, 5, "正确")
    raw = {
        "messages": [
            {},
            {
                "content": "### INTERACTION HISTORY\n"
                + "\n\n".join([a, b, c, c, d])
                + "\n\n### CURRENT QUESTION\n"
                + current
            },
        ]
    }

    def card(records):
        return [
            {},
            {
                "content": "当前题\n"
                + current
                + "\n学情记录\n"
                + json.dumps({"可引用历史": records}, ensure_ascii=False)
                + "\n预测诊断：x"
            },
        ]

    assert candidates(raw, card([a, b, c])) == {"21": 1, "22": 0}
    with pytest.raises(ValueError):
        candidates(raw, card([a, b, d]))
