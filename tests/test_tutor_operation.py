import unittest
from scripts.experiments.tutor_operation.extract import ops, key
from scripts.experiments.tutor_operation.roles import roles, signature, classify
from scripts.experiments.tutor_operation.switch import choose, bounds
from scripts.experiments.tutor_operation.features import describe, fit, risk
from scripts.experiments.tutor_operation.train import partition


class Tests(unittest.TestCase):
    def test_skip(self):
        for t in [
            "0-10的范围内？",
            "22 + 3□。",
            r"22+3\square。",
            "[2678-2679]",
            "算22×5",
            "3.2+7。",
            "3+7×8。",
        ]:
            self.assertEqual(list(ops(t)), [], t)

    def test_exact(self):
        t = "先算 22 × 5 等于多少？再算137-5。"
        marks = list(ops(t))
        self.assertEqual([m["key"] for m in marks], ["5*22", "137-5"])
        for m in marks:
            self.assertEqual(t[m["at"] : m["end"]], m["literal"])
        self.assertNotEqual(key(5, "-", 137), key(137, "-", 5))

    def test_roles(self):
        a = signature(19, "*", 49, roles("商为49，余数是19．"))
        self.assertEqual(a, "余数|*|商")
        self.assertEqual(a, signature(22, "*", 5, roles("137除以某数，商22余5")))
        self.assertNotIn(22, roles("商22余22"))
        c = dict(role=[a], pos=[], literal=[])
        self.assertFalse(classify(c, "137除以某数，商22余5", "137-5=132。")["total"])

    def test_gate(self):
        self.assertEqual(bounds(None, None, False), (0.0, 0.0))
        self.assertEqual(bounds(None, 4, True), (-1, 3))
        self.assertFalse(choose({"role": [1]}, {"role": [2]}, "role"))
        self.assertTrue(choose({"role": [1]}, {}, "role"))
        self.assertFalse(choose({"total": [1]}, {}, "role"))

    def test_update(self):
        s = "137除以某数，商22余5"
        data = [dict(stem=s, key=k, label=i) for i, k in enumerate(["137-5", "5*22"])]
        m = fit(data, "full")
        self.assertGreater(risk(m, "5*22", s), risk(m, "137-5", s))
        self.assertEqual(describe(s, "30*60"), describe(s, "3*60"))
        self.assertEqual(sum(bool(b) for b in partition(data, 1216)), 1)


if __name__ == "__main__":
    unittest.main()
