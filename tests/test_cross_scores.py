"""Missing outcomes must be shared by identical replies even in an interaction."""

import unittest

from scripts.experiments.study_cards.harness.cross_scores import (
    bounds,
    exact,
    stat,
    vector,
)


class MissingTest(unittest.TestCase):
    def setUp(self):
        self.score = {
            "history_score": 1,
            "strategy_score": 2,
            "coherence_score": 3,
            "comprehension_score": 4,
            "overall_score": 5,
        }
        self.x = {
            "qid": "5",
            "source": {"A": "A", "B": "B", "C": "A", "D": "B"},
            "scores": {"A": None, "B": self.score, "C": None, "D": self.score},
        }

    def test_interaction(self):
        for v in bounds(self.x, {"A": 1, "B": -1, "C": -1, "D": 1}):
            self.assertTrue((v == 0).all())
        self.assertEqual(vector(self.score).tolist(), [1, 2, 3, 4, 2.5, 5])

    def test_denominator(self):
        y = dict(self.x, scores={"A": self.score, "B": self.score})
        r = stat([self.x, y], {"B": 1, "A": -1})
        self.assertEqual(r["clusters"], 1)
        self.assertEqual([v[4] for v in r["bounds"]], [-1.25, 0.75])
        self.assertEqual(r["ci"], r["bounds"])

    def test_exact(self):
        self.assertEqual(exact([0, 0]), 1)
        self.assertEqual(exact([1, 1, 1, 0]), 0.25)
        self.assertEqual(exact([1, -1]), 1)
