"""Check supervised reduction, right-alignment and evidence-free training witnesses."""

from types import SimpleNamespace

import pytest
import torch

from scripts.experiments.study_cards.content_opsd import logits as read
from scripts.experiments.study_cards.next_step.prepare import validate
from scripts.experiments.study_cards.next_step.run import supervised as loss


@pytest.mark.parametrize("alpha", [0.25, 0.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ce(alpha, dtype):
    torch.manual_seed(42)
    uncut = torch.randn(9, 51, dtype=dtype, requires_grad=True)
    z = uncut[5:]
    y = [1, 34, 13, 45]
    actual, norms, _ = loss(z, y, alpha, 4)
    assert not uncut.grad[:5].any()
    expected = uncut[5:].detach().double().softmax(-1)
    expected[torch.arange(4), y] -= 1
    expected *= alpha / 16
    torch.testing.assert_close(
        uncut.grad[5:].double(), expected, atol=0.00003, rtol=0.006
    )
    assert min(norms) > 0 and actual > 0


def test_shift():

    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(1))

        def forward(self, input_ids, logits_to_keep, use_cache):
            assert not use_cache
            assert input_ids.tolist() == [[1, 2, 3, 11, 12, 13, 14]]
            return SimpleNamespace(logits=input_ids[:, -logits_to_keep:])

    assert read(Fake(), [1, 2, 3, 11, 12], [13, 14, 99]).tolist() == [12, 13, 14]


def test_bad_or_good():
    row = {"options": {"B": "$$6$$"}, "answer": ["B"]}
    assert validate("1094", "4*2-2", row) == [6]
    with pytest.raises(AssertionError):
        validate("1094", "4*2+2", row)
    assert validate(
        "3817",
        "10,(122-14)/9*10+14,(122-14)/9*10",
        {"answer": ["10", "134", "120"], "options": {}},
    ) == [10, 134, 120]
