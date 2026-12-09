import unittest

import torch

from scripts.experiments.opd_evolver.privilege_method_probe import (
    control_facts,
    measure,
)
from scripts.experiments.opd_evolver.slow_cycle_data import LABELS


class MethodAuditTest(unittest.TestCase):
    def test_same_length_control_prefers_temporally_comparable_history(self):
        def block(n, date):
            return f"[{n}]\n加法\n知识点: 加法\n时间: {date}T00:00:00\n结果: 正确"

        old = [block(n, "2020-01-01") for n in range(197)]
        cited, near = [block(n, "2021-01-01") for n in (300, 301)]
        current = block(400, "2021-01-02")
        row = {
            "problem": "历史作答\n"
            + "\n\n".join([*old, cited, near])
            + "\n当前题\n"
            + current,
            "facts": [cited],
        }

        class Tok:
            def encode(self, text, **kwargs):
                return [1, 2, 3]

        selected, proof = control_facts(row, Tok())
        self.assertEqual(selected, [near])
        self.assertTrue(proof[0]["within_calipers"])
        self.assertEqual(proof[0]["control_hours"], 24)

    @torch.inference_mode()
    def test_cached_four_paths_match_separate_full_vocabulary_forwards(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(10)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=64,
                hidden_size=24,
                intermediate_size=48,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        ).eval()
        prefix = [6, 7, 8, 9]
        paths = dict(
            zip(LABELS, [[12], [11, 20], [10, 20, 30], [15, 12, 20, 21]], strict=True)
        )
        got = measure(model, prefix, paths)
        logits = model(torch.tensor([prefix])).logits[0, -1].float()
        starts = [path[0] for path in paths.values()]
        self.assertAlmostEqual(
            got["first_vocab_mass"], logits.softmax(0)[starts].sum().item(), places=6
        )
        torch.testing.assert_close(
            torch.tensor(got["first_distribution"]), logits[starts].softmax(0)
        )
        for i, path in enumerate(paths.values()):
            ids = torch.tensor([prefix + path])
            outputs = model(ids).logits[0, len(prefix) - 1 : -1].float().log_softmax(-1)
            value = outputs.gather(1, torch.tensor(path)[:, None]).sum().item()
            self.assertAlmostEqual(got["string_logprob"][i], value, places=5)
