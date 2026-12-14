import unittest

import torch

from scripts.experiments.math_tutor_opd.pair_opd import pair_loss
from scripts.experiments.math_tutor_opd.public_revision import public_replies


class TutorPolicyFeedbackTest(unittest.TestCase):
    def test_preference_specific_gradient_and_reward_freezing(self):
        logp = torch.tensor([-1.1, -2.8], requires_grad=True)
        reward = torch.tensor([-2.0, 3.0], requires_grad=True)
        kl = pair_loss(logp, reward)
        grad, teacher = torch.autograd.grad(kl, (logp, reward), allow_unused=True)
        expected = logp.detach().softmax(0) - reward.detach().softmax(0)
        torch.testing.assert_close(grad, expected)
        self.assertIsNone(teacher)
        uniform_gradient = torch.autograd.grad(
            pair_loss(logp, torch.zeros_like(reward)), logp
        )[0]
        self.assertGreater((grad - uniform_gradient).norm().item(), 0.5)
        torch.testing.assert_close(kl, pair_loss(logp.flip(0), reward.flip(0)))

    def test_two_revisions_only_use_public_information_and_share_draft(self):
        case = {
            "group": "visible-key",
            "problem": "2+3?",
            "dialog_history": [{"user": "Student", "text": "4."}],
            "ground_truth_response": {"text": "HIDDEN_REFERENCE"},
            "reference_solution": "HIDDEN_SOLUTION",
            "is_correct": "HIDDEN_CORRECTNESS",
        }
        calls = []

        def ask(system, prompt, limit):
            calls.append((system, prompt, limit))
            return {"text": "reply-" + str(len(calls))}

        result = public_replies(case, ask)
        self.assertEqual([x[2] for x in calls], [72, 96, 72, 96, 72])
        self.assertTrue(all("HIDDEN_" not in s + p for s, p, _ in calls))
        self.assertTrue(all("reply-1" in p for _, p, _ in calls[1:]))
        self.assertNotIn("reply-2", calls[4][1])
        self.assertEqual(result["responses"]["step"]["text"], "reply-5")
