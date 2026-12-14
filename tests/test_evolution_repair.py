import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def target(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "scripts/experiments/skill_evolution")
    )
    return importlib.import_module("verified_targets")


@pytest.mark.parametrize("mode", ["uniform", "sft", "repair"])
@pytest.mark.parametrize("balance", [True, False])
def test_loss(target, mode, balance):
    t = torch.tensor(
        [[4.0, 1, 0], [0, 3, 1], [3, 1, 0], [1, 1, 2], [3, 1, 0], [0, 1, 2]],
        requires_grad=True,
    )
    y = torch.tensor([0, 1, 2, 1, 0, 1])
    s = torch.tensor([[0.0, 1, 2]] * 6, requires_grad=True)
    tag = mode + ("Balanced" if balance else "")
    q = target.targets_for(t, y, tag)
    a = target.weights_for(y, tag, s)
    assert torch.allclose(
        a,
        torch.tensor(
            [2 / 15, 2 / 15, 1 / 3, 2 / 15, 2 / 15, 2 / 15] if balance else [1 / 6] * 6
        ),
    )
    for i in range(6):
        if mode == "sft" or (mode == "repair" and i in (2, 3, 5)):
            assert q[i, y[i]].item() == 1
        else:
            assert torch.allclose(q[i], t.detach()[i].softmax(0))
    loss = (
        a * torch.nn.functional.kl_div(s.log_softmax(1), q, reduction="none").sum(1)
    ).sum()
    loss.backward()
    assert torch.allclose(s.grad, (s.detach().softmax(1) - q) * a[:, None], atol=1e-7)
    assert t.grad is None


def test_reject_invalid(target):
    with pytest.raises(ValueError):
        target.targets_for(
            torch.full((6, 3), torch.nan), torch.zeros(6, dtype=torch.long), "repair"
        )
    with pytest.raises(ValueError):
        target.weights_for(
            torch.zeros(6, dtype=torch.long), "repairBalanced", torch.ones(6)
        )


def test_no_fit_on_heldout(target):
    check = importlib.import_module("recheck")
    rng = np.random.default_rng(88)
    z = rng.normal(size=(100, 3))
    y = np.arange(100) % 3
    f = np.arange(100) % 5
    a, aa = check.cv(z, y, f)
    y[f == 2] = 2
    b, bb = check.cv(z, y, f)
    assert aa[2] == bb[2] and np.array_equal(a[f == 2], b[f == 2])


def test_frozen_head_and_weakest(target):
    h = importlib.import_module("local_head")
    torch.manual_seed(8)
    study = {
        "base": torch.tensor([[2.0, 0, 1], [0, 2.0, 1], [2.0, 0, 1]]),
        "y": torch.arange(3),
        "x": torch.randn(3, 896),
    }
    w = torch.zeros((3, 896), requires_grad=True)
    assert h.focus(w, study)[0] == 2
    assert torch.equal(h.logits(w, study), study["base"])
    assert torch.equal(
        h.logits(w, study), h.logits(w, {**study, "y": torch.full((3,), -1)})
    )
    h.logits(w, study).sum().backward()
    assert w.grad.norm() > 0


def test_input_independent_of_truth(target):
    lf = importlib.import_module("local_features")
    x = {
        "history": [[1000, "45", 1]],
        "skill": "面积",
        "stem": "题面",
        "concepts": ["角度"],
        "g": 0,
    }
    assert lf.kc_chat(x) == lf.kc_chat({**x, "g": 1, "uid": "wrong"})
