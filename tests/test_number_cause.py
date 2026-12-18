import unittest

import numpy as np

from scripts.experiments.study_cards.number_cause.analysis import metric, summarize


class TestNumberCause(unittest.TestCase):
    def sample(self):
        x = np.full((2, 3, 10), -8.0)
        x[0, -1, 1] = -3
        x[1, -1, 6] = -5
        x[0, -1, 0] = -6
        x[1, -1, 5] = -7
        return {
            "a": 2,
            "b": 7,
            "high": "34",
            "digit_logp": x.tolist(),
            "greedy": [[3, 4, 1], [7, 4, 6]],
        }

    def test_direction_and_free(self):
        z = metric(self.sample(), list(range(10)))
        self.assertEqual(z["prev"], 4)
        self.assertEqual(z["prev2"], 1.5)
        self.assertEqual(z["contrast"], 2.5)
        self.assertAlmostEqual(z["prev_mass"], (np.exp(-19) + np.exp(-21)) / 2)
        self.assertEqual(z["prev_free"], 0.5)
        self.assertEqual(z["prev_argmax"], 1.0)

    def test_cancellation_and_reversal(self):
        r = self.sample()
        r["digit_logp"].reverse()
        self.assertEqual(metric(r, list(range(10)))["contrast"], -2.5)
        r["digit_logp"][0] = r["digit_logp"][1]
        self.assertEqual(metric(r, list(range(10)))["contrast"], 0.0)

    def test_groups(self):
        rows = [
            {"qid": q, "A": {"contrast": float(x)}, "B": {"contrast": float(x + 1)}}
            for q, x in zip(["a", "a", "b"], [1, 3, -2], strict=True)
        ]
        z = summarize(rows, ["A", "B"])
        self.assertEqual(z["clusters"], 2)
        self.assertAlmostEqual(z["A"]["contrast"]["mean"], 2 / 3)
        self.assertEqual(z["A"]["contrast"]["equal_questions"], 0)
        self.assertEqual(z["B-A"]["contrast"]["ci"], [1, 1])
