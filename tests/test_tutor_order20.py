"""Frozen-panel mirror checks and order-combination algebra. No inference."""

import unittest
from copy import deepcopy
from statistics import mean

from scripts.experiments.tutor_order20.__main__ import plan, stage
from scripts.experiments.tutor_order20.combine import combine_pair
from scripts.experiments.tutor_order20.design import reverse_card, reverse_row
from scripts.experiments.tutor_prune20 import ARMS, d
from scripts.experiments.tutor_prune20 import SRC as PRUNE_SRC
from scripts.experiments.tutor_prune20.design import build as original
from scripts.experiments.tutor_prune20.design import payload


class TestOrder20(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, _ = original()
        cls.reversed = [reverse_row(x) for x in cls.base]

    def test_fixed_panel_and_labels(self):
        cfg = plan(False, self.reversed)
        self.assertEqual(cfg["fit_ids"], d.read(d.PANEL)["fit"])
        self.assertEqual(cfg["primary"], ["Wm", "Rm"])
        self.assertEqual(cfg["treatment"], "reversed")
        self.assertEqual(cfg["probe_people"], 128)
        self.assertEqual(cfg["opt_steps"], 0)
        self.assertEqual(cfg["dev_ids"], [])
        self.assertNotEqual(cfg["code"], cfg["original_code"])
        self.assertEqual(
            cfg["original_code"], {p.name: d.sha(p) for p in PRUNE_SRC.glob("*.py")}
        )

    def test_all_messages(self):
        out = payload(self.reversed)
        unchanged = 0
        for f, r, remote in zip(self.base, self.reversed, out, strict=True):
            self.assertEqual(f["lengths"], r["lengths"])
            self.assertEqual(f["removed"], r["removed"])
            self.assertEqual(f["messages"]["public"], r["messages"]["public"])
            self.assertEqual(f["trajectory"], remote["trajectory"])
            self.assertEqual(f["choice"], remote["choice"])
            self.assertEqual(f["citation"], remote["citation"])
            unchanged += int(f["messages"]["joint"] == r["messages"]["joint"])
            for k in ARMS[1:]:
                a, b = f["messages"][k], r["messages"][k]
                self.assertEqual(a, reverse_card(b))
                owner = lambda msg: d.card({"public": msg})["可引用历史"]
                self.assertEqual(owner(a)[::-1], owner(b))
                self.assertTrue(
                    b[1]["content"].endswith(a[1]["content"].split("\n预测诊断")[1])
                )
        self.assertEqual(unchanged, 26)

    def test_no_rematching(self):
        paired = 0
        for x, y in zip(self.base, self.reversed, strict=True):
            if not x["match"]["count"]:
                continue
            paired += 1
            pos = lambda c, a: mean(
                c["records"][q]["position"] for q in c["removed"][a]
            )
            self.assertGreater(pos(x, "Wm"), pos(x, "Rm"))
            self.assertLess(pos(y, "Wm"), pos(y, "Rm"))
            self.assertEqual(pos(x, "Wm") + pos(y, "Wm"), pos(x, "Rm") + pos(y, "Rm"))
        self.assertEqual(paired, 93)

    def test_two_order_algebra_with_toy_values(self):
        f = {
            "id": "example",
            "records": {"a": {"position": 1}, "b": {"position": 2}},
            "values": {a: {"digit": 0.25} for a in ARMS},
        }
        r = deepcopy(f)
        r["records"] = {"a": {"position": 2}, "b": {"position": 1}}
        r["values"]["Wm"]["digit"] = 0.75
        av, delta = combine_pair(f, r)
        self.assertEqual(av["values"]["Wm"]["digit"], 0.5)
        self.assertEqual(delta["values"]["Wm"]["digit"], 0.5)
        self.assertEqual(delta["values"]["public"]["digit"], 0)
        r["id"] = "other"
        with self.assertRaises(AssertionError):
            combine_pair(f, r)

    def test_validation_scope(self):
        with self.assertRaises(ValueError):
            stage("x/../outside")
        bad = deepcopy(self.base[0]["messages"]["joint"])
        bad[1]["content"] = bad[1]["content"].replace("\n学情记录\n", "other")
        with self.assertRaises((IndexError, AssertionError)):
            reverse_card(bad)
