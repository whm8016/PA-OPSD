"""Local fixed-prefix checks. No inference or calls to the remote model."""
import math
from pathlib import Path
import unittest
from scripts.experiments.v4_opsd128 import probe
from scripts.experiments.v4_opsd128 import probe_compare as check


class TestV4Probe(unittest.TestCase):
    def test_margin_order_and_ties(self):
        self.assertEqual(check.compare_logits([2., 1.]), 1.)
        for logits in ([], [1.], [1., 2., 3.], [math.nan, 1.], [1., math.inf]):
            with self.assertRaises(AssertionError):
                check.compare_logits(logits)
        group = [dict(right=y, index=i, B=x) for i, y, x in
                 [(1, True, 1), (1, False, -1), (2, False, 0), (3, True, -1)]]
        report = check.arm_stats(group, "B")
        self.assertEqual(report["strict_hits"], 2)
        self.assertEqual(report["wrong"]["tie"], 1)
        self.assertEqual(report["people_all_hit"], 1)
        self.assertAlmostEqual(report["student_mean_accuracy"], 1/3)

    def test_pair_rank_not_accuracy(self):
        tests = [dict(id=i, index=i, diagnosis="A", right=y, pos=1, current="q", old="old",
                      unique=u, B=m, E=n) for i, y, u, m, n in
                 [(1, True, True, 2., 1.), (2, False, True, 1., -1.), (3, True, False, 2., 1.)]]
        pairs = check.paired(tests, "BE")
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["B_gap"], 1.)
        self.assertFalse(pairs[0]["B_both"])
        self.assertTrue(pairs[0]["E_both"])

    def test_fixed_cases_and_boundaries(self):
        self.assertEqual(probe.digest(check.PUBLIC), check.PUBLIC_SHA)
        data = probe.rows(check.PUBLIC)
        trials = check.card_rows(check.PUBLIC, probe.cases, probe.rows)
        self.assertEqual(len(trials), 450)
        self.assertEqual(len({i for i, pos in trials}), 128)
        self.assertEqual(sum(v["same_second"] for v in trials.values()), 60)
        self.assertEqual(sum(v["right"] for v in trials.values()), 313)
        data[1]["public"][1]["content"] += "!"
        with self.assertRaises(AssertionError):
            probe.cases(data, "B")

    def test_teacher_direct_repetition(self):
        p = Path("outputs/pa_opsd/v4_opsd128_20261224_r1/materials03/fit.jsonl")
        if not p.exists():
            self.skipTest("Requires the archived teaching notes.")
        trials = check.card_rows(p, probe.cases, probe.rows)
        self.assertEqual(sum(v["note_repeats_outcome"] for v in trials.values()), 112)
        self.assertEqual({i for (i, pos), v in trials.items() if v["annotated"] and not v["note_repeats_outcome"]},
                         {37, 43, 74})


if __name__ == "__main__":
    unittest.main()
