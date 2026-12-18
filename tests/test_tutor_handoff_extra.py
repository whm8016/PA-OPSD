import unittest
from scripts.experiments.tutor_handoff.source import split_history
from scripts.experiments.tutor_handoff.content import avg, diff, FIELDS
from scripts.experiments.tutor_handoff.accept import fit, select
from scripts.experiments.tutor_handoff.pack import ends
from scripts.experiments.tutor_handoff.model import descriptor


class TestOffline(unittest.TestCase):
    def test_four_not_five(self):
        self.assertEqual(avg(dict(zip(FIELDS, [1, 2, 3, 4, 5]))), 2.5)
        self.assertIsNone(avg(None))

    def test_missing(self):
        z = diff(
            ["x", "a", "b", "c"],
            ["x", "d", "e", "f"],
            ["q1", "q2", "q3", "q3"],
            [None, 3, None, 4],
            [None, None, 4, 3],
        )
        self.assertEqual(z["bounds"], [-1, 1])
        self.assertEqual([z["rated"], z["changed"], z["wins"], z["ties"]], [2, 3, 1, 1])
        self.assertEqual(z["paired"]["q"], 2)
        self.assertEqual(z["changed_only"]["mean"], 1)

    def test_history(self):
        t = '时间: 2021-01-03T07:12:37\n学情记录\n{"可引用历史": ["[1]\\n时间: 2021-01-03T07:12:36"]}'
        self.assertEqual(split_history(t), (["[1]"], [1]))
        with self.assertRaises(AssertionError):
            split_history(t.replace(":36", ":37"))

    def test_readback(self):
        a = "看题目。你能算吗？然后加2。"
        b = "看题目。你能算吗？这样就行。"
        r = dict(t=a, ends=ends(a), e=3, p=2)
        s = dict(t=b, ends=ends(b))
        self.assertNotEqual(descriptor(r, 2, "full"), descriptor(s, 2, "full"))
        z = fit([(r, 2, 1), (s, 2, -1)], "full")
        self.assertGreater(select(r, 2, z["w"], "full"), select(s, 2, z["w"], "full"))
        self.assertEqual(
            select(r, 2, z["w"], "full"), select(dict(r, e=0, p=3), 2, z["w"], "full")
        )


if __name__ == "__main__":
    unittest.main()
