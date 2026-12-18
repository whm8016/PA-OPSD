import unittest
from scripts.experiments.tutor_handoff.pack import ends
from scripts.experiments.tutor_handoff.ask import questions, make, weak
from scripts.experiments.tutor_handoff.model import cut, outcome, options, simple
from scripts.experiments.tutor_handoff.learn import groups


class TestHandoff(unittest.TestCase):
    def case(self, s):
        return dict(t=s, q="123", i=2, stem="题面", ends=ends(s), p=2, e=4, d=3)

    def test_bounds(self):
        r = self.case("我们试试。先算多少？一共8个。减法写错。")
        self.assertEqual(cut(r, 2), "我们试试。先算多少？")
        self.assertEqual([outcome(r, b)["ok"] for b in options(r)], [0, 1, 0, 0])
        self.assertEqual(outcome(r, 3)["use"], 1)
        self.assertEqual(outcome(r, 4)["err"], 1)
        self.assertEqual(questions(r), [2])

    def test_placeholder(self):
        r = self.case("先看。90 - ? = 55。\n你先试算一下？")
        self.assertFalse(any(cut(r, b).endswith("- ?") for b in options(r)))
        self.assertEqual(simple(r)["question"], len(r["ends"]))

    def test_sentinel(self):
        r = self.case("先看。继续。")
        self.assertEqual(make(r)["B"], [2])
        self.assertEqual(questions(r), [])

    def test_qtarget(self):
        a = self.case("加起来是多少？ 5+4=9。")
        b = self.case("加起来是多少？ 先自己算一遍。")
        self.assertEqual(make(a)["F"][0], make(b)["F"][0])
        self.assertTrue(weak(a, 1))
        self.assertFalse(weak(b, 1))

    def test_grouping(self):
        a = self.case("你好。")
        b = dict(a, stem="题 面")
        self.assertEqual(max(map(len, groups([a, b], 1216))), 2)


if __name__ == "__main__":
    unittest.main()
