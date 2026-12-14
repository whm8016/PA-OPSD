import unittest
from contextlib import nullcontext
from importlib.util import find_spec


@unittest.skipUnless(find_spec("sklearn"), "requires scikit-learn")
class StrictFeatures(unittest.TestCase):
    def test_empty_history_is_a_valid_cold_start(self):
        from scripts.experiments.study_cards.classifier_content import unpack

        question = (
            "[7]\n填空: 求面积。\n知识点: 面积\n时间: 2021-04-08T10:00:00\n结果: 错误"
        )
        text = (
            "### INTERACTION HISTORY\n\n\n### CURRENT QUESTION\n"
            + question
            + "\n\n### MEMORY QUERIES\n"
        )
        self.assertEqual(unpack({"messages": [{}, {"content": text}]}), (question, []))

    def test_same_time_outcome_and_question_result_do_not_affect_features(self):
        import numpy as np

        from scripts.experiments.study_cards.classifier_content import features

        def record(day, result):
            return f"[7]\n填空: 求面积。\n知识点: 面积\n时间: 2021-04-{day:02}T10:00:00\n结果: {result}"

        current = record(8, "错误")
        snap = np.zeros(8), np.ones(8)
        first = features(current, [record(4, "正确"), record(8, "错误")], snap)
        second = features(
            record(8, "正确"), [record(4, "正确"), record(8, "正确")], snap
        )
        np.testing.assert_equal(first, second)
        self.assertEqual(first[1]["相关作答数"], 1)
        self.assertEqual(first[1]["可引用历史"], [record(4, "正确")])


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class ContentAlignment(unittest.TestCase):
    def test_same_rollout_shift_and_reduction(self):
        from types import SimpleNamespace

        import torch

        from scripts.experiments.study_cards.content_opsd import objective

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.linspace(0, 0.3, 7))

            def disable_adapter(self):
                return nullcontext()

            def forward(self, input_ids, logits_to_keep, use_cache):
                out = input_ids.cumsum(1)[:, :, None] * self.w
                return SimpleNamespace(logits=out[:, -logits_to_keep:])

        model = Model()
        rollout = [3, 2, 1]
        loss = objective(model, [1], [2, 1], rollout)
        terms = []
        for j in range(len(rollout)):
            s = ((1 + sum(rollout[:j])) * model.w).softmax(-1)
            t = ((3 + sum(rollout[:j])) * model.w.detach()).softmax(-1)
            m = (s + t) / 2
            terms.append(((s * (s / m).log() + t * (t / m).log()) / 2).sum())
        expected = torch.stack(terms).mean()
        torch.testing.assert_close(loss, expected, rtol=1e-4, atol=1e-6)
        a, b = [torch.autograd.grad(v, model.w)[0] for v in (loss, expected)]
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
