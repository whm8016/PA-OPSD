import unittest

import torch

from scripts.experiments.study_cards import content_compare as compare
from scripts.experiments.study_cards.content_opsd import divergence, teacher_messages


class ContentMethods(unittest.TestCase):
    def test_batched_decode_ignores_left_padding_and_stops_per_row(self):
        from types import SimpleNamespace

        class Decoder(torch.nn.Module):
            generation_config = SimpleNamespace(eos_token_id=[7, 8])

            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.tensor(0.0))

            def generate(self, inputs, attention_mask, **kwargs):
                torch.testing.assert_close(inputs, torch.tensor([[7, 3], [4, 5]]))
                torch.testing.assert_close(
                    attention_mask, torch.tensor([[0, 1], [1, 1]])
                )
                return torch.cat((inputs, torch.tensor([[6, 8, 7], [2, 4, 7]])), dim=1)

        outputs = compare.generate(
            Decoder(), [[3], [4, 5]], SimpleNamespace(eos_token_id=7)
        )
        self.assertEqual(outputs, [[6, 8], [2, 4, 7]])

    def test_kl_direction_reduction_and_teacher_detach(self):
        student = torch.tensor([[2.0, 1.0, -1.0], [1.0, 0.0, 0.0]], requires_grad=True)
        teacher = torch.tensor([[0.0, 1.0, 0.0], [0.0, -2.0, 1.0]], requires_grad=True)
        for name in ("forward_kl", "reverse_kl"):
            loss = divergence(student, teacher, name)
            s, t = student.softmax(-1), teacher.detach().softmax(-1)
            p, q = (t, s) if name == "forward_kl" else (s, t)
            ref = sum(
                sum(a * (a / b).log() for a, b in zip(px, qx)) for px, qx in zip(p, q)
            ) / len(p)
            torch.testing.assert_close(loss, ref)
            torch.testing.assert_close(
                torch.autograd.grad(loss, student, retain_graph=True)[0],
                torch.autograd.grad(ref, student)[0],
            )
            self.assertIsNone(torch.autograd.grad(loss, teacher, allow_unused=True)[0])

    def test_reference_only_in_teacher(self):
        row = {
            "public": [
                {"role": "system", "content": "a"},
                {"role": "user", "content": "b"},
            ],
            "private": "step",
            "example": "demo",
        }
        self.assertNotIn("demo", teacher_messages(row, "step")[1]["content"])
        self.assertIn("demo", teacher_messages(row, "step_reference")[1]["content"])
        self.assertEqual(row["public"][1]["content"], "b")

    def test_nested_public_panels(self):
        rows = list(range(140))
        self.assertEqual(compare.panel(rows, "short"), compare.panel(rows, "pilot")[:4])
        self.assertEqual(len(set(compare.panel(rows, "pilot"))), 32)
        self.assertEqual(len(compare.panel(rows, "formal")), 140)
