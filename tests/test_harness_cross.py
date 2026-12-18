"""Regression checks on leakage, estimands and student-keyed Content reuse."""

import unittest
from copy import deepcopy

from scripts.experiments.study_cards.harness.cross import cross, messages
from scripts.experiments.study_cards.harness.cross_analysis import flip, measure
from scripts.experiments.study_cards.harness.cross_position import effect, endpoints
from scripts.experiments.study_cards.harness.cross_queue import plan


class HarnessTest(unittest.TestCase):
    def test_shared_priority(self):
        from scripts.experiments.study_cards.harness.shared_first import shared_first

        a, b, c = ("[1]结果: 正确", "[2]结果: 正确", "[3]结果: 错误")
        self.assertEqual(shared_first([a, c], [c, b, a]), [a, c, b])
        self.assertEqual(shared_first([c], [c, b, a]), [b, c, a])
        self.assertEqual(shared_first([a], []), [])
        self.assertEqual(shared_first([], [c, c]), [c, c])
        self.assertEqual(shared_first([c], ["[4]结果: 错误", c]), [c, "[4]结果: 错误"])

    def test_use(self):
        args = (["3", "4", "6", "6"], ["正确", "错误", "错误", "正确"], "1", {"3", "8"})
        s = measure(*args, "[1][8][4]", [1])
        self.assertTrue(s["outside"] and s["wrong"] and s["retrieved"])
        self.assertFalse(s["matched"] or s["only_good"])
        s = measure(*args, "[1][3,6]", [1] * 192)
        self.assertTrue(s["cap"] and s["matched"] and s["only_good"])
        self.assertFalse(s["exact_matched"] or s["wrong"])
        s = measure(*args, "", [])
        self.assertTrue(s["empty"] and not s["only_good"] and not s["cites"])

    def test_same_student(self):
        d = {a: {"text": v} for a, v in zip("ABCD", ["x", "y", "x", "y"])}
        jobs, links = plan([dict(id=i, **d) for i in range(2)], {0: {"score": 1}})
        self.assertEqual([v["id"] for v in jobs], [0, 1])
        self.assertEqual(links[0]["source"], {"A": "A", "B": "B", "C": "A", "D": "B"})
        self.assertIsNone(links[1]["previous"])

    def test_cluster(self):
        self.assertEqual(flip([0, 0, 0], [1, 1, 1]), 1)
        self.assertEqual(flip([0, 1, 2], [1, 1, 1]), 0.25)
        self.assertEqual(flip([1, 1], [1, -1]), 1)

    def test_rank_swap(self):
        def cell(vals, used):
            return {
                "records": [q + "结果: 正确" for q in vals],
                "visible": vals,
                "prediction": "x",
                "used": used,
            }

        x = {
            "qid": "0",
            "id": 0,
            "i": 1,
            "refs": ["2"],
            "strict": True,
            "B": cell(["1", "2"], ["1"]),
            "R": cell(["2", "1"], ["2"]),
        }
        a = endpoints(x)
        self.assertEqual(effect([a])["delta"], 1)
        self.assertEqual(effect([a], True)["delta"], 1)
        x["R"]["used"] = ["1"]
        a = endpoints(x)
        self.assertEqual(effect([a])["delta"], 0)
        self.assertEqual(effect([a])["ties"], 1)

    def test_time(self):
        def text(q, day):
            return f"[{q}]\n时间: 2021-01-0{day}T00:00:00\n结果: 正确"

        cur = text(202, 2)
        h = [text(i, 1 if i != 1 else 2) for i in range(199)]
        raw = {
            "sample_id": "m",
            "messages": [
                {},
                {
                    "content": "### INTERACTION HISTORY\n"
                    + "\n\n".join(h)
                    + "\n\n### CURRENT QUESTION\n"
                    + cur
                    + "\n\n### MEMORY QUERIES\nX"
                },
            ],
        }

        def row(i, label):
            return {
                "id": "m",
                "prediction": label,
                "public": messages(
                    cur, {"card": {"可引用历史": [h[i]]}, "prediction": label}
                ),
            }

        a = row(0, "Conceptual Gap")
        d = dict(
            row(2, "Procedural Error"),
            positions=[3],
            baseline=a["prediction"],
            memory=["PRIVATE"],
        )
        p = cross(a, d, raw)
        self.assertNotIn("PRIVATE", str(p))
        self.assertEqual(p["A"]["prediction"], p["B"]["prediction"])
        self.assertEqual(p["C"]["prediction"], p["D"]["prediction"])
        with self.assertRaises(AssertionError):
            cross(row(1, "Conceptual Gap"), d, raw)
        e = deepcopy(d)
        e["positions"] = [4]
        with self.assertRaises(AssertionError):
            cross(a, e, raw)
