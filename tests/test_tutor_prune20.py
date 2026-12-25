"""Local only. No new predictions or GPU calls."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.experiments.tutor_prune20 import ARMS, LABELS, PROBE, d
from scripts.experiments.tutor_prune20.__main__ import plan, receipt_ok, stage
from scripts.experiments.tutor_prune20.audit import estimate, readout, validate
from scripts.experiments.tutor_prune20.design import build, choose, payload, shorten


class TestPrune20(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.stats = build()
        cls.base = d.rows(PROBE / "panel.jsonl")
        cls.labels = d.rows(LABELS / "labels.jsonl")
        cls.material = payload(cls.panel)
        cls.archive = {
            (s["id"], s["arm"]): s
            for s in d.rows(PROBE / "result/scores.jsonl")
            if s["arm"] in ARMS
        }

    def test_lock(self):
        cfg = plan(False, self.panel)
        self.assertEqual(cfg["primary"], ["Wm", "Rm"])
        self.assertEqual(cfg["fit_ids"], d.read(d.PANEL)["fit"])
        self.assertEqual(len(cfg["dev_ids"]), 0)
        self.assertEqual(cfg["probe_people"], 128)
        self.assertEqual(self.stats["matched"], 93)
        self.assertEqual(self.stats["same_count_removed"], 107)
        self.assertEqual(self.stats["gap_at_most_16"], 49)
        self.assertEqual(self.stats["full_forwards"], 1037)

    def test_scope(self):
        for base, x, remote in zip(self.base, self.panel, self.material, strict=True):
            self.assertEqual(list(x["messages"]), list(ARMS))
            self.assertEqual(
                set(remote),
                {
                    "id",
                    "messages",
                    "choice",
                    "citation",
                    "trajectory",
                    "lengths",
                    "archived_public",
                },
            )
            for k in ("public", "joint", "select"):
                self.assertEqual(base["messages"][k], remote["messages"][k])
            for k in ("trajectory", "citation", "choice"):
                self.assertEqual(base[k], remote[k])
            for rec in x["records"].values():
                self.assertLess(rec["time"], x["strict"]["cutoff"])

    def test_body_only(self):
        for orig, x in zip(self.base, self.panel, strict=True):
            suffix = orig["messages"]["joint"][1]["content"].removeprefix(
                orig["messages"]["public"][1]["content"]
            )
            full = d.card({"public": orig["messages"]["public"]})
            self.assertTrue(suffix)
            for key in ("W", "Wm", "Rm"):
                cond = x["messages"][key]
                self.assertTrue(cond[1]["content"].endswith(suffix))
                changed = d.card({"public": cond})
                for field, value in full.items():
                    if field != "可引用历史":
                        self.assertEqual(changed[field], value)
                for a, b in zip(full["可引用历史"], changed["可引用历史"], strict=True):
                    old = a.splitlines()[0][1:-1]
                    if old in x["removed"][key]:
                        self.assertEqual(
                            b, "\n".join([a.splitlines()[0], *a.splitlines()[-2:]])
                        )
                        self.assertTrue(a.endswith("正确" if key == "Rm" else "错误"))
                    else:
                        self.assertEqual(a, b)
            self.assertEqual(len(x["removed"]["Wm"]), len(x["removed"]["Rm"]))
            if not x["match"]["count"]:
                self.assertEqual(x["messages"]["Wm"], orig["messages"]["joint"])
                self.assertEqual(x["messages"]["Rm"], orig["messages"]["joint"])

    def test_mapping_guard(self):
        x = self.panel[0]
        with self.assertRaises(AssertionError):
            shorten(x["messages"]["public"], x["messages"]["joint"], {}, {}, ())

    def test_closest_length_then_time(self):
        meta = {
            k: {"time": f"2021-05-01T0{i}:02:12", "position": i}
            for i, k in enumerate("abcd")
        }
        lengths = {"a": 5, "b": 8, "c": 6, "d": 6}
        view = lambda qs: (None, lengths[qs[0]])
        w, r, m = choose(["a"], ["b", "c", "d"], meta, view)
        self.assertEqual((w, r, m["length_gap"]), (("c",), ("a",), 1))

    def test_old_scores_unchanged(self):
        for x, label in zip(self.panel, self.labels, strict=True):
            pub = self.archive[x["id"], "public"]
            for a in ("public", "joint", "select"):
                row = self.archive[x["id"], a]
                validate(row, x, pub)
                vals = readout(row, label, x["first_scope"])
                if not x["citation"]["path"]:
                    self.assertEqual(vals["digit"], 0)
                if label["label"] == "wrong":
                    self.assertLess(vals["observed_signed"], 0)

    def test_bad_trajectory_rejected(self):
        x = self.panel[2]
        pub = self.archive[x["id"], "public"]
        bad = deepcopy(pub)
        bad["trajectory"][0] += 1
        with self.assertRaises(AssertionError):
            validate(bad, x, pub)

    def test_same_anchor_statistics(self):
        # Validate the reduction against the actual previous D baseline without inventing treatments.
        data = []
        for j, (x, label) in enumerate(zip(self.panel, self.labels, strict=True), 1):
            vals = {
                a: readout(self.archive[x["id"], a], label, x["first_scope"])
                for a in ("joint", "select")
            }
            data.append(
                dict(
                    x,
                    ordinal=j,
                    scope=x["first_scope"],
                    q=x["current"],
                    marker=label["anchor"],
                    digits=len(x["citation"]["path"]),
                    values=vals,
                )
            )
        got = estimate(data, "select", "joint")
        ref = d.read(PROBE / "paired.json")["contrasts"]["select_vs_joint"]["all"]
        self.assertEqual(got["n_measurable"], 92)
        for field in ("mean", "person_mean"):
            self.assertAlmostEqual(
                got[field]["digit"], ref[field]["digit_mass"], places=10
            )
        self.assertAlmostEqual(
            got["mean"]["observed_signed"], 0.00020597104330161075, places=10
        )
        self.assertNotEqual(got["mean"]["digit"], got["person_mean"]["digit"])
        for lohi in (0, 1):
            self.assertAlmostEqual(
                got["ci95"]["digit"][lohi], ref["ci95"]["digit_mass"][lohi], places=10
            )

    def test_guard(self):
        with self.assertRaises(ValueError):
            stage("../../old")
        home = Path(".codex_tmp/harness20")
        home.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=home) as folder:
            p = Path(folder)
            d.dump(p / "verified.json", {"passed": True})
            (p / "payload").mkdir()
            d.dump(p / "payload/bind.json", {})
            self.assertFalse(receipt_ok(p, {}))
