import ast
import zipfile

from scripts.experiments.dk_teacher128 import PRE, card, inputs, load, qid


def test_attribution():
    assert inputs.validate("修改｜“加上 9”｜应为减", "请加上9。")
    assert inputs.validate("修改｜原稿中的“加上 9”｜应为减", "请加上9。")
    assert not inputs.validate("修改｜原稿中的“9+4”｜符号错", "9-4")
    for s in ("保留｜不错", "修改｜｜意见", "修改｜减去9｜无", "未决｜看不到图"):
        assert not inputs.validate(s, "请加上9。")


def test_input_alignment():
    f, d = load()
    assert (len(f), len(d)) == (128, 140)
    assert not set(map(qid, f)) & set(map(qid, d))
    for x in f + d:
        assert not any(h.startswith("[" + qid(x) + "]") for h in card(x)["可引用历史"])
    for a in ("continue", "demo", "joint", "feedback"):
        for x, y in zip(f, inputs.build_arm(a), strict=True):
            assert x["id"] == y["id"] and x["public"] == y["public"]
            assert ("teacher" in y) == (a in ("joint", "feedback"))


def test_paired_denominator():
    import numpy as np

    from scripts.experiments.dk_teacher128.compare import pair

    ids = ["same", "same", "different"]
    a, b = np.array([3.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0])
    p = pair(a, b, ids)
    assert p["n"] == p["compared"] == p["win"] == 3
    assert p["ci"] == [1.0, 1.5]
    a[2] = np.nan
    p = pair(a, b, ids)
    assert p["ci"] is None and p["n"] == 3 and p["compared"] == 2
    assert p["all_bounds"] == [1 / 3, 5 / 3]


def test_actual_bundle_shift_and_gradients():
    import torch

    def function(module, name):
        with zipfile.ZipFile(PRE / "code.zip") as z:
            m = ast.parse(z.read("scripts/experiments/study_cards/" + module + ".py"))
        m.body = [
            f for f in m.body if isinstance(f, ast.FunctionDef) and f.name == name
        ]
        ns = {"torch": torch}
        exec(compile(m, module, "exec"), ns)
        return ns[name]

    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, logits_to_keep, use_cache):
            from types import SimpleNamespace

            assert not use_cache
            return SimpleNamespace(logits=input_ids[:, -logits_to_keep:])

    logits = function("content_opsd", "logits")
    assert logits(Fake(), [8, 2, 1], [3, 4, 5]).tolist() == [1, 3, 4]
    loss = function("bridge_opd", "loss_fn")
    x = torch.zeros((10, 2), requires_grad=True)
    t = torch.tensor([[1.0, 0.0]] * 10, requires_grad=True)
    loss(x, t, "forward").backward()
    assert t.grad is None
    expected = (
        (x.softmax(-1) - t.softmax(-1)) * torch.tensor([3] * 8 + [1] * 2)[:, None] / 26
    )
    assert torch.allclose(x.grad, expected)
