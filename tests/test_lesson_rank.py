import json
import random
import unittest

from scripts.experiments.study_cards.harness.cross_scores import bounds
from scripts.experiments.study_cards.lesson_rank.features import (
    equations,
    panel,
    utility,
)
from scripts.experiments.study_cards.lesson_rank.neighbor import replacement
from scripts.experiments.study_cards.lesson_rank.select import choose


def public():
    card = {
        "可引用历史": [
            f"[{q}]\n填空: 计算\n知识点: 运算\n时间: 2020-01-01\n结果: {v}"
            for q, v in [(12, "正确"), (14, "错误")]
        ]
    }
    content = (
        "当前题\n[13]\n填空: 计算\n知识点: 运算\n时间: 2020-03-01\n学情记录\n"
        + json.dumps(card, ensure_ascii=False)
        + "\n预测诊断：Recall Failure\n教学策略：Retrieval Practice\n请直接写教学反馈。"
    )
    return [{"role": "system", "content": ""}, {"role": "user", "content": content}]


class TestLessonRank(unittest.TestCase):
    def test_math(self):
        self.assertEqual(
            list(equations("计算0.1+0.2=0.3。再列12×6+18=84朵。")),
            [("0.1+0.2=0.3", True), ("12*6+18=84", False)],
        )
        for phrase in (
            "3x+2=9。",
            "3+4=5",
            "3÷0=1。",
            "3×2=5？",
            "3×2=6=7。",
            "10÷3=3.33约等于。",
            "3×4=10%。",
            "2**2=5。",
        ):
            self.assertFalse(list(equations(phrase)))

    def test_tiers(self):
        texts = [
            "[12]正确。",
            "[14]正确。",
            "[13]这题。",
            "[12]和[15]。",
            "[12]算2×4=6。",
            "",
        ]
        self.assertEqual(
            [v["tier"] for v in panel(public(), texts)], [2, 0, 1, 0, 0, 0]
        )

    def test_selection(self):
        good = "[12]想想。"
        texts = ["[14]写下你想到的算式。", good, "想一想。"]
        for order in (texts, texts[::-1]):
            sel, _ = choose(public(), order, {"rank": {"weights": {"size": 1}}})
            self.assertEqual(order[sel["main"]], good)
            self.assertEqual(order[sel["rank"]], texts[0])

    def test_unseen_ref(self):
        self.assertEqual(
            utility(public(), "[18]想想", "[18]想想"),
            utility(public(), "[19]想想", "[18]想想"),
        )

    def test_alias(self):
        q = replacement("1525", {"1513", "2356"}, random.Random(42))
        self.assertEqual(len(q), 4)
        self.assertTrue(abs(int(q) - 1525) > 2)
        self.assertIsNone(replacement("3", set("123456789"), random.Random(42)))

    def test_shared_missing(self):
        row = {"source": {"a": "u", "b": "u"}, "scores": {"u": None}}
        for v in bounds(row, {"a": 1, "b": -1}):
            self.assertTrue((v == 0).all())
