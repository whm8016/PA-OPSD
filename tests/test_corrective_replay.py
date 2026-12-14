import json
from unittest.mock import patch

import pytest

from scripts.experiments.diagnosis_probe import corrective_replay as cr


def test_causal_pair_and_effective_update():
    torch = pytest.importorskip("torch")
    torch.manual_seed(42)
    # Three prefix positions, followed by the first gold token. Target token
    # 2 is predicted from position 2; its continuation from position 3.
    hidden = torch.randn(4, 8)
    frozen = torch.randn(7, 8) * 0.1
    a = (torch.randn(2, 8) * 0.1).requires_grad_()
    b = (torch.randn(7, 2) * 0.1).requires_grad_()

    def state():
        return {
            k: t.detach().clone()
            for k, t in (("x.lora_A.weight", a), ("x.lora_B.weight", b))
        }

    original = state()
    z = hidden @ (frozen + 2 * b @ a).T
    z.retain_grad()
    tgt = torch.tensor([2, 4])
    loss, ce, contrast = cr.objective(z[-len(tgt) :], tgt, 3)
    expected_ce = -(z.log_softmax(-1)[2, 2] + z.log_softmax(-1)[3, 4]) / 2
    assert torch.allclose(expected_ce, ce)
    assert torch.allclose(contrast, -z[2, [2, 3]].log_softmax(0)[0])
    prevmargin = (z[2, 2] - z[2, 3]).item()
    loss.backward()
    assert torch.count_nonzero(z.grad[:2]) == 0 and z.grad[2, 2] < 0 < z.grad[2, 3]
    torch.optim.SGD([a, b], lr=0.001).step()
    updated = hidden @ (frozen + 2 * b @ a).T
    assert (updated[2, 2] - updated[2, 3]).item() > prevmargin
    expected = (
        2 * (b @ a - original["x.lora_B.weight"] @ original["x.lora_A.weight"]).norm()
    )
    measured = cr.effective_delta(original, state(), 2)
    assert measured > 0 and measured == pytest.approx(expected.item(), abs=1e-6)


def test_unbound_official_generation_is_rejected(tmp_path, monkeypatch):
    from scripts.experiments.gold_evidence_first import scale

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(cr.ev, "dev_inputs", lambda bundle: {"ids": ["a", "b"]})
    monkeypatch.setattr(cr, "check_receipt", lambda *a: {})
    monkeypatch.setattr(scale, "verify_runtime", lambda *a: None)
    (tmp_path / "generation.json").write_text(json.dumps({"old": True}))
    with (
        patch.object(scale, "infer", side_effect=AssertionError("Unexpected GPU use")),
        pytest.raises(ValueError, match="no settings binding"),
    ):
        cr.evaluate(tmp_path, "sha", tmp_path, tmp_path, tmp_path, 8194, True)
