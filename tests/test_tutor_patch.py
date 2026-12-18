import unittest
from scripts.experiments.tutor_patch.prepare import edit, vary
from scripts.experiments.tutor_patch.stable import pairs, featurize, predict
from scripts.experiments.tutor_patch.contrast import modified
from scripts.experiments.tutor_patch.analyze import win
from scripts.experiments.tutor_patch.score import avg
from scripts.experiments.tutor_handoff.pack import ends


class TestPatch(unittest.TestCase):
    def test_pool(self):
        self.assertEqual(pairs(2, 8), [0, 1])
        self.assertEqual(pairs(0, 3), [1, 2, 3])
        self.assertEqual(pairs(1, 1), [0])

    def test_first(self):
        self.assertEqual(predict([0.0, -1.0, -2.0])["pos"], 0)
        self.assertEqual(predict([0.0, 1.0, 1.0])["pos"], 1)
        self.assertEqual(win(0.0, 0.0), 0.5)

    def test_distance(self):
        self.assertEqual(edit("要除以90", "要除以9"), 1)
        self.assertEqual(edit("换方向", "换方向"), 0)

    def test_all_occurrences(self):
        pre = "刚才你答对了[3812]，我们来看一看。"
        r, sp = vary(pre + "以90算，除以90。", [("以90", "以9", "以九十")])
        self.assertEqual(len(sp), 2)
        self.assertEqual(r["fix"], pre + "以9算，除以9。")

    def test_cite_fixed(self):
        with self.assertRaises(AssertionError):
            vary(
                "今天继续来看看我们刚才做过的这道题目[32]。", [("[32]", "[33]", "[34]")]
            )

    def test_target_only(self):
        t = "先看。先看。继续。"
        r = dict(t=t, stem="题目", ends=ends(t), e=2)
        new = modified(r, "先看", "我们来看看")
        self.assertEqual(new["t"], "先看。我们来看看。继续。")
        self.assertEqual(new["ends"], ends(new["t"]))

    def test_no_labels(self):
        t = "继续看[1234]。先算减法。"
        r = dict(t=t, stem="哪个数更大", ends=ends(t), e=1)
        self.assertEqual(
            featurize(r, 2, "rich"),
            featurize(dict(r, e=2, t=t.replace("1234", "4321")), 2, "rich"),
        )
        self.assertEqual(featurize(r, 0, "rich"), {})

    def test_average(self):
        self.assertEqual(
            avg(
                dict(
                    history_score=1,
                    strategy_score=2,
                    coherence_score=3,
                    comprehension_score=4,
                    overall_score=5,
                )
            ),
            2.5,
        )


if __name__ == "__main__":
    unittest.main()
