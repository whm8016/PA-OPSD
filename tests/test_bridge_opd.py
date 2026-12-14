import json

import pytest
import torch

from scripts.experiments.study_cards import bridge_opd as op


def sample():
    history = ["[3]\n看图列方程\n知识点: 几何\n时间: 2020-01-01\n结果: 正确"]
    text = "当前题\n[5]\n等腰三角形\n知识点: 几何\n时间: 2020-01-02\n结果: 错误\n学情记录\n"
    text += (
        json.dumps({"可引用历史": history}, ensure_ascii=False)
        + "\n预测诊断：Conceptual Gap"
    )
    return {
        "public": [{"content": "数学老师"}, {"content": text}],
        "private": "私有切入点",
    }


def test_no_forced_history():
    row = sample()
    chat, target = op.view(row)
    assert not target and "绝不提过去" in chat[1]["content"]
    assert row["private"] not in row["public"][1]["content"]
    row["public"][1]["content"] = row["public"][1]["content"].replace(
        "2020-01-01", "2020-01-02"
    )
    with pytest.raises(ValueError):
        op.view(row)


@pytest.mark.parametrize("method", ["online", "fixed", "reverse"])
def test_weighting(method):
    s = torch.randn(10, 5, requires_grad=True)
    t = torch.randn(10, 5, requires_grad=True)
    loss = op.loss_fn(s, t, method)
    a, b = (s, t) if method == "reverse" else (t, s)
    per = torch.distributions.kl_divergence(
        torch.distributions.Categorical(logits=a),
        torch.distributions.Categorical(logits=b),
    )
    torch.testing.assert_close(loss, (3 * per[:8].sum() + per[8:].sum()) / 26)
    loss.backward()
    assert t.grad is None and s.grad.norm(dim=1).min() > 0
