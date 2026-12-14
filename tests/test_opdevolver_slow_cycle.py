"""Regression tests for slow-cycle privilege boundaries, updates and admission."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.experiments.opd_evolver import slow_cycle_data as data


def row(label="Recall Failure", key="local"):
    history = [
        f"[{i}]\n旧题\n知识点: 几何, 三角形\n时间: 2020-01-01T00:00:00\n结果: 正确"
        for i in range(198)
    ]
    history.append("[844]\n另一题\n知识点: 其他\n时间: 2020-01-02T00:00:00\n结果: 正确")
    now = "[921]\n当前题\n知识点: 几何, 三角形\n时间: 2020-01-02T00:00:00\n结果: 错误"
    prob = "历史作答\n" + "\n\n".join(history) + "\n当前题\n" + now
    return {"id": key, "problem": prob, "card": data.evidence(prob), "gold": label}


class SlowDataTest(unittest.TestCase):
    def test_public_fields_do_not_depend_on_reference(self):
        r = row()
        original = data.prompt(r, "public", "独特的候选经验")
        self.assertEqual(
            original,
            data.prompt(
                dict(r, gold="secret label", card="secret card"), "public", "other rule"
            ),
        )
        a = data.prompt(r, "gold", "独特的候选经验")
        b = data.prompt(r, "gold_rule", "独特的候选经验")
        self.assertEqual(a[0], b[0])
        self.assertEqual(
            b[1]["content"], a[1]["content"] + "\n候选诊断经验：独特的候选经验"
        )
        self.assertNotIn(
            "训练参考诊断", data.prompt(r, "blind_rule", "独特的候选经验")[1]["content"]
        )
        for text, expected in [
            ("844", "same_time_only"),
            ("[22]", "strict_prior_qid"),
            ("NONE", "abstained"),
            ("900", "unknown_qid"),
            ("22 or 33", "invalid_format"),
        ]:
            self.assertEqual(data.citation_status(r["problem"], text), expected)


@unittest.skipUnless(find_spec("peft"), "PEFT required for the model path")
class SlowModelTest(unittest.TestCase):
    def test_fixed_teacher_real_tiny_update(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from scripts.experiments.opd_evolver import slow_cycle as slow

        torch.set_num_threads(1)
        torch.manual_seed(42)
        conf = Qwen2Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            tie_word_embeddings=False,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=2,
        )
        m = slow.attach(Qwen2ForCausalLM(conf))
        m.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        slow.reduce_mlp_peak(m)

        class Tok:
            eos_token_id = 2

            def encode(self, text, add_special_tokens=False):
                return [17, 18]

            def decode(self, ids):
                return "NONE"

        tok = Tok()
        initial = {
            n: p.detach().cpu().clone()
            for n, p in m.named_parameters()
            if p.requires_grad
        }
        realrows = [row(key=str(i)) for i in range(3)]
        seen = []

        def prompts(tok, r, view, rule):
            seen.append((r["id"], view))
            return {"public": [4, 5], "gold": [4, 5, 21], "gold_rule": [4, 5, 21, 22]}[
                view
            ]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(slow, "tokens", prompts),
        ):
            p = Path(tmp)
            receipts = [
                slow.train_arm(
                    m, tok, realrows, "rule", arm, p / arm, [10, 11, 12, 13], initial
                )
                for arm in ("gold", "gold_rule")
            ]
            self.assertEqual(receipts[0]["initial"], receipts[1]["initial"])
            self.assertNotEqual(receipts[0]["final"], receipts[1]["final"])
            for rec in receipts:
                self.assertEqual(rec["steps"], 2)
                self.assertTrue(rec["teacher_fixed"])
                self.assertGreater(rec["delta_l2"], 0)
            first = data.rows(p / "gold" / "steps.jsonl")[0]
            second = data.rows(p / "gold_rule" / "steps.jsonl")[0]
            self.assertEqual(first["rollout"], second["rollout"])
            self.assertEqual(first["student"], second["student"])
            self.assertNotEqual(first["teacher"], second["teacher"])
            self.assertEqual(len(seen), 12)
            (p / "eval").mkdir()
            with patch.object(
                slow,
                "tokens",
                side_effect=lambda t, r, v, s: (
                    [4, 5] if v == "public" else self.fail("evaluation privilege")
                ),
            ):
                slow.evaluate(m, tok, realrows, "rule", [10, 11, 12, 13], p / "eval")
            self.assertEqual(data.read(p / "eval/diagnosis_summary.json")["total"], 3)

    def test_teacher_gate_and_invalid_denominator(self):
        from scripts.experiments.opd_evolver import slow_cycle as slow

        panel = [{"id": str(i), "gold": g} for i, g in enumerate(data.LABELS)]
        rec = []
        for i, r in enumerate(panel):
            correct = [int(j == i) * 4.0 for j in range(4)]
            wrong = [0.0, 0.0, 4.0, 0.0] if i == 0 else correct
            rec.append(
                {
                    "id": r["id"],
                    "blind": wrong,
                    "blind_rule": correct,
                    "gold": correct,
                    "gold_rule": [2 * x for x in correct],
                }
            )
        self.assertTrue(slow.admission(panel, rec)["passed"])
        self.assertFalse(
            slow.admission(panel, [dict(r, blind=r["blind_rule"]) for r in rec])[
                "passed"
            ]
        )
        self.assertFalse(
            slow.admission(panel, [dict(r, gold_rule=r["gold"]) for r in rec])["passed"]
        )
        with self.assertRaises(ValueError):
            slow.admission(panel, rec[::-1])
        result = slow.metrics(panel, [None, *data.LABELS[1:]])
        self.assertEqual(result["matrix"][0][-1], 1)
        self.assertEqual(result["total"], 4)
