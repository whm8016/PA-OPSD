import unittest
from unittest.mock import patch

from scripts.experiments.study_cards.step_transfer.actions import supported
from scripts.experiments.study_cards.step_transfer.metric import comparison, prepare
from scripts.experiments.study_cards.step_transfer.policy import moves, policy
from scripts.experiments.study_cards.step_transfer.scores import summarize
from scripts.experiments.study_cards.step_transfer.stable import replace


def record(number, body, skill="带余除法", date="2020-01-01", result="正确"):
    return f"[{number}]\n填空: {body}\n知识点: {skill}\n时间: {date}\n结果: {result}"


def public(records):
    prompt = (
        "当前题\n"
        + record(
            11, "被除数与除数相加，已知商和余数。", date="2021-01-02", result="错误"
        )
        + "\n学情记录\n{}\n预测诊断：Recall Failure\n教学策略：Retrieval Practice\n请直接写教学反馈。"
    )
    return replace(
        [{"role": "system", "content": ""}, {"role": "user", "content": prompt}],
        records,
    )


class TestStepTransfer(unittest.TestCase):
    def test_guards(self):
        self.assertFalse(
            supported(
                "isosceles",
                record(12, "等腰三角形的两条边的长度分别为3和4", "图形认知"),
            )
        )
        self.assertFalse(
            supported("split", record(15, "十个苹果分给3个小朋友。", "整数拆分"))
        )
        self.assertNotIn("倍", moves("age", "当你像我这么大时，我才5岁。")[2])
        self.assertIn("倍", moves("age", "哥哥年龄是弟弟的两倍。")[2])

    def test_routes(self):
        for s in ("不能经过", "不想经过", "不允许经过", "无法通行", "绕开"):
            self.assertIn("划去", moves("path", "这次" + s + "书店。")[1])
        self.assertIn("两段", moves("path", "必须经过书店。")[1])

    def test_number_shift(self):
        a = record(12, "除数3，余数2。question_12-image_0")
        b = record(76, "除数4，余数1。question_76-image_0")
        self.assertEqual(prepare(a), prepare(b))
        self.assertEqual(
            comparison(prepare(a), prepare(b)), comparison(prepare(b), prepare(a))
        )

    @patch(
        "scripts.experiments.study_cards.step_transfer.policy.predict",
        return_value=("division", "1118", 0.72),
    )
    def test_eligibility(self, _):
        model = {"gate": 0.5, "examples": []}
        a, b = [record(i, "找出除数。") for i in (41, 43)]
        base = "之前做过[43]和[41]。"
        for cards in [[a, b], [b, a]]:
            self.assertEqual(policy(public(cards), base, model)[1]["link"], "43")
        for cards in [[], [record(11, "除数")], [record(12, "除数", result="错误")]]:
            self.assertEqual(policy(public(cards), base, model)[0], base)
        with self.assertRaises(AssertionError):
            policy(public([record(13, "除数", date="2021-01-02")]), base, model)

    def test_denominator(self):
        s = dict.fromkeys(
            [
                "history_score",
                "strategy_score",
                "coherence_score",
                "comprehension_score",
                "overall_score",
            ],
            3,
        )
        rows = [
            {
                "qid": str(i),
                "source": {"uniform": "uniform", "system": arm},
                "scores": {"uniform": None, "transfer": s},
            }
            for i, arm in enumerate(["uniform", "transfer"])
        ]
        result = summarize(rows)
        self.assertEqual(result["arms"]["system"]["valid"], 1)
        self.assertEqual([x[4] for x in result["effect"]["bounds"]], [-1, 1])
        self.assertIsNone(result["complete"])
