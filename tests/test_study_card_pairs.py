import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("sklearn"), "requires scikit-learn")
class SolvedQuestionPairs(unittest.TestCase):
    def test_half_recall_uses_positive_training_margins(self):
        import numpy as np

        from scripts.experiments.study_cards.pair_recall import half_recall_cutoff

        for margins, mask, expected in [
            ([100, 1, 2, 3], [False, True, True, True], 2),
            ([3, 1], [True, True], 3),
            ([1, 1, 1], [True, True, True], 1),
        ]:
            self.assertEqual(half_recall_cutoff(margins, np.array(mask)), expected)

    @staticmethod
    def event(qid, body, result, tag="面积", date="2021-01-02"):
        return f"[{qid}]\n填空: {body}\n知识点: {tag}\n时间: {date}T12:00:00\n结果: {result}"

    def test_public_solved_event_preserves_ties_and_direction(self):
        from scripts.experiments.study_cards.question_pairs import pair_features

        now = self.event(10, "判断哪条是高", "错误")
        right = self.event(11, "计算面积", "正确")
        records = [
            self.event(12, "比较大小", "正确", tag="整数"),
            right,
            self.event(13, "计算", "错误"),
        ]
        numeric, acts, lexical, trace = pair_features(now, records)
        self.assertEqual([p["position"] for p in trace], [2])
        self.assertEqual(numeric["同刻正确先例"], 1)
        self.assertEqual(acts["计算→识别"], 1)
        self.assertIn("曾问/面积", lexical)
        self.assertIn("现问/哪条", lexical)
        self.assertEqual(
            pair_features(self.event(10, "判断哪条是高", "正确"), records),
            (numeric, acts, lexical, trace),
        )

    def test_empty_pair_and_future_event(self):
        from scripts.experiments.study_cards.question_pairs import pair_features

        now = self.event(10, "计算面积", "错误")
        self.assertEqual(pair_features(now, []), ({}, {}, {}, []))
        with self.assertRaises(ValueError):
            pair_features(now, [self.event(11, "求值", "正确", date="2021-01-03")])
