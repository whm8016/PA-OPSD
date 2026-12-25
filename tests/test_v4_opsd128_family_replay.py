"""Read-only CPU checks. No GPU, model, generated samples, API or report writes."""
import unittest
from pathlib import Path

import numpy as np

from scripts.experiments.v4_opsd128 import family_replay as audit

ROOT = Path("outputs/pa_opsd/v4_opsd128_20261224_r1")


class FamilyReplay(unittest.TestCase):
    def test_original_tokens_and_unmeasured_later_occurrences(self):
        examples = audit.tokenizer_check()["examples"]
        self.assertEqual(examples["答错了"], [99590, 106670])
        self.assertEqual(examples["答对了"], [99590, 32664, 34187])
        rows = audit.rp.rows(ROOT/"replayPrep01/panel.jsonl")
        for row in rows:
            row["occurrences"] = audit.occurrences(row)
            row["sampled_106670"] = row["tokens"].count(106670)
        coverage = audit.coverage(rows)
        self.assertEqual((coverage["total"], coverage["eligible_old"], coverage["replayed"]), (81, 80, 79))
        self.assertEqual(coverage["merged_excluded"], {"做错了": 0, "答错了": 0, "算错了": 1})
        self.assertEqual(coverage["sampled_106670"], 1)
        self.assertEqual([(x["i"], x["pos"], x["token"]) for x in coverage["missing"]],
                         [(58, 97, 106670), (100, 102, 32664)])
        self.assertTrue(all(x["teacher_probabilities"] is x["gradient_difference"] is None
                            for x in coverage["missing"]))
        self.assertEqual(rows[105]["occurrences"][0]["prefix_sha"], rows[105]["prefix_sha"])

    def test_full_vocab_ties_and_sensitivity(self):
        z = np.full(audit.replay.VOCAB, -100.)
        z[[32664, 28726, 106670, 32100, 106858, 38182]] = np.log([.30, .10, .15, .09, .06, .30])
        p = audit.replay.probabilities(z)[0]
        result = audit.teacher(z, p)
        self.assertEqual(result["top_ids"], [32664, 38182])
        self.assertAlmostEqual(result["p"]["对"], .30)
        self.assertAlmostEqual(result["other"], .45)
        self.assertAlmostEqual(result["margin"]["main"], .05)
        self.assertAlmostEqual(result["margin"]["extended"], -.04)

    def test_kl_sign_and_family_shift_via_finite_difference(self):
        ids = [32664, 28726, 106670, 32100, 38182]
        p_e, p_b = np.zeros((2, audit.replay.VOCAB))
        p_e[ids] = [.45, .08, .21, .11, .15]
        p_b[ids] = [.26, .03, .44, .08, .19]
        n = 132
        g = audit.difference(p_e, p_b, n)
        self.assertLess(g["dg"]["对"], 0.)
        self.assertGreater(g["dg"]["错了"], 0.)
        self.assertLess(g["dg"]["错"], 0.)
        z = np.array([1.2, -.3, .88, .1, .45])
        def kl_difference(v):
            q = np.exp(v)/np.exp(v).sum()
            def kl(p):
                return np.sum(p*np.log(p/q))
            return (kl(p_e[ids])-kl(p_b[ids])) * .5/(4*n)
        for key, direction in (("main", [0, 1, 1, 0, 0]), ("extended", [0, 1, 1, 1, 0])):
            eps = 1.e-5
            d = eps*np.array(direction)
            slope = (kl_difference(z+d)-kl_difference(z-d))/(2*eps)
            self.assertAlmostEqual(slope, g["dg_sum_wrong"][key], places=12)
        self.assertAlmostEqual(g["dg_contrast"]["main"], -(.45-.29-(.26-.47))*.5/(4*n))

    def test_archived_row_12_sample_vs_frozen_teacher(self):
        row = audit.rp.rows(ROOT/"replayPrep01/panel.jsonl")[11]
        old = audit.rp.rows(ROOT/"replayAudit01/events.jsonl")[11]
        values = {a: audit.replay.vocabulary(ROOT/"replay01_gpu", 12, a) for a in audit.rp.ARMS}
        evidence = audit.paired(row, old, values)
        teachers = evidence["teacher"]
        self.assertEqual(row["tokens"][22:25], [99590, 32664, 34187])
        self.assertEqual([teachers[a]["top_id"] for a in audit.rp.ARMS], [106670]*3+[32664])
        self.assertGreater(teachers["B"]["margin"]["single"], 0)
        self.assertLess(teachers["B"]["margin"]["main"], 0)
        self.assertLess(evidence["E_minus_B"]["dg"]["对"], 0)
        self.assertGreater(evidence["E_minus_B"]["dg"]["错了"], 0)


if __name__ == "__main__":
    unittest.main()
