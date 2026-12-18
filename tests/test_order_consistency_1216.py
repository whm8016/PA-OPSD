"""Real training card permutations, selected digits and full-vocabulary loss."""

import json
from pathlib import Path

import tokenizers
import torch

from scripts.experiments.study_cards.grounded_opd import consistency as c
from scripts.experiments.study_cards.grounded_opd import order_augment as aug

ROOT = Path("outputs/pa_opsd/grounded_opd_bupt_20261215_r1/panel01")
TOKENIZER = Path(".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json")


def test_local_js_backward():
    torch.manual_seed(42)
    a, b = [torch.randn(12, 16, requires_grad=True) for _ in range(2)]
    k = [2, 3, 8]
    v = c.js(a, b, k)
    assert v > 0 and torch.equal(v, c.js(b, a, k))
    assert abs(c.js(a, a, k).item()) < 1e-6
    v.backward()
    for z in a, b:
        assert z.grad.norm(dim=-1).nonzero().flatten().tolist() == k
    # Analytical mixture KL using probabilities for an independent gradient check.
    x, y = [z.detach().clone().requires_grad_() for z in (a, b)]
    u, w = x[k].softmax(-1), y[k].softmax(-1)
    m = (u + w) / 2
    target = ((u * (u / m).log() + w * (w / m).log()).sum(-1) / 2).mean()
    target.backward()
    assert torch.allclose(v, target, atol=1e-6)
    assert torch.allclose(x.grad, a.grad, atol=1e-6)
    assert torch.allclose(y.grad, b.grad, atol=1e-6)


def test_digits():
    tok = tokenizers.Tokenizer.from_file(str(TOKENIZER))

    class Codec:
        def encode(self, text, add_special_tokens=False):
            return tok.encode(text, add_special_tokens=add_special_tokens).ids

        def decode(self, t):
            return tok.decode(t, skip_special_tokens=False)

    tc = Codec()
    for text, digits in [
        ("历史[224]和[77]题 [9]、[9]。<|im_end|>", "7799"),
        ("[224]无其他，只有公式 23 和未完成[134", ""),
        ("[0]？[1999]。", "01999"),
    ]:
        t = tc.encode(text)
        idx = aug.digit_positions(tc, t, "224")
        assert tc.decode([t[i] for i in idx]) == digits


def test_real_inputs():
    data = [
        json.loads(r) for r in (ROOT / "train.jsonl").read_text("utf8").splitlines()
    ]
    before = json.dumps(data)
    for seed, expected in [(314, 259), (2718, 240)]:
        panel = data.copy()
        assert c.prepare(panel, f"consistent{seed}") == seed
        pairs = {r["id"]: r for r in data}
        assert sum(r["edit"] is not None for r in panel) == 307
        assert sum(r["public"] != pairs[r["id"]]["public"] for r in panel) == expected
        for row in panel:
            src = pairs[row["id"]]
            assert row["content"] == src["content"] and row["good"] == src["good"]
            assert row["teacher"][1]["content"].startswith(row["public"][1]["content"])
            if row["edit"]:
                assert row["edit"]["success"] in row["good"]
                assert row["edit"]["wrong"] in set(row["visible"]) - set(row["good"])
    assert json.dumps(data) == before
