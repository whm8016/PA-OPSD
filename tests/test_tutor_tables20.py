"""Offline reporting must preserve units, direction, and separate denominators."""
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.experiments.tutor_loss20 import tables as t


class PairedTables(unittest.TestCase):
    def test_fixed_diagnosis_source_is_defined_by_experiment(self):
        folder = Path("unread")
        diag = {"n": 140, "correct": 111}
        for key in ("mask", "placebo"):
            record = dict(passed=True, smoke=False, api=0, sha="known", treatment=key,
                          n=140, diagnosis_fixed_offline=diag)
            with patch.object(t, "read", return_value=record) as reader:
                self.assertEqual(t.fixed_diagnosis(key, folder, "known"), diag)
                reader.assert_called_once_with(folder / "verified.json")
            for bad in (dict(sha="wrong"), dict(treatment="b0"), dict(smoke=True),
                        dict(api=1), dict(passed=False), dict(n=4), dict(diagnosis_fixed_offline={"n": 4})):
                with self.subTest(key=key,bad=bad):
                    with patch.object(t, "read", return_value={**record, **bad}):
                        with self.assertRaises(AssertionError):
                            t.fixed_diagnosis(key, folder, "known")
        with patch.object(t, "read", return_value={"diagnosis_fixed_offline": diag}) as reader:
            self.assertEqual(t.fixed_diagnosis("b0", folder, "known"), diag)
            reader.assert_called_once_with(folder / "audit.json")

    def setUp(self):
        base = dict.fromkeys(t.MATH + t.LOCAL, 0)
        base.update(E=40, P=36, D=3, U=7, full=4, outside=15, never=2,
                    claim_wrong=3, risk=6, truncated=9, n_math=86)
        other = dict(base, E=38, P=38, outside=16, risk=7, truncated=9)
        self.groups = {"prev": dict(name="基准", local=base),
                       "new": dict(name="新组", local=other)}
        pairs = {}
        for key in t.TOPICS:
            n = 86 if key in ("E", "full") else 140
            delta = other[key] - base[key]
            pairs[key] = dict(n=n, on=delta+2, off=2, delta=delta,
                              change_pp=100*delta/n, ci_pp=[-4., 5.])
        self.source = dict(groups=self.groups, pairs={"new-prev": pairs})

    def test_independent_math_and_history(self):
        m, h, _ = t.table_people(self.groups)
        self.assertEqual(m[1][1:], [40, 36, 3, 7, 4, 0, 0])
        self.assertEqual(h[1][2:4], [15, 2])
        for k, v in (("P", 35), ("full", 87), ("outside", 141), ("never", 16), ("risk", 2)):
            with self.subTest(k=k):
                a = deepcopy(self.groups)
                a["prev"]["local"][k] = v
                with self.assertRaises(AssertionError):
                    t.table_people(a)

    def test_difference_and_percentage_sign(self):
        rv = t.paired(self.source)
        self.assertEqual(len(rv), len(t.TOPICS))
        by = {row["metric"]: row for row in rv}
        self.assertEqual((by["E"]["delta"], by["outside"]["delta"]), (-2, 1))
        self.assertEqual(t.estimates([by["E"]])[1],
                         ["NEW 减 PREV", "-2", 0, 2, "-2.33", "[-4.00, +5.00]"])
        self.assertEqual(t.estimates([by["outside"]])[1][4], "+0.71")
        for field, val in (("n", 140), ("on", 3), ("off", 0), ("change_pp", 2.33), ("delta", 2)):
            with self.subTest(field=field):
                s = deepcopy(self.source)
                s["pairs"]["new-prev"]["E"][field] = val
                with self.assertRaises(AssertionError):
                    t.paired(s)

    def test_cell_width_empty_vs_zero(self):
        self.assertEqual(t.make([["组", "值"], ["a|b\nc", 0], ["甲", ""]])[2:4],
                         ["|a\\|b c|0|", "|甲|—|"])
        with self.assertRaises(AssertionError):
            t.make([["组", "数"], ["短行"]])

    def test_first_difference_counts_and_mask_does_not_change_prefix(self):
        a=[dict(gold=[1,2,3],tokens=[1,4,3]),
           dict(gold=[1,2,3],tokens=[0,2,3]),
           dict(gold=[1,2,3],tokens=[1,2,3,4])]
        self.assertEqual(t.common_prefix(a),
                         dict(total=6,active=6,median=2,lt8=3,longest=3))
        b=t.common_prefix(a,[{"drop":[1,2]},{"drop":[1]},{"drop":[2]}])
        self.assertEqual((b["total"],b["active"]),(6,4))
        with self.assertRaises(ValueError):
            t.common_prefix(a,[{"drop":[]}])


if __name__ == "__main__":
    unittest.main()
