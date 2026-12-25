import unittest

from scripts.experiments.factedu.guard import flags


class TestFactEduGuard(unittest.TestCase):
    def setUp(self):
        self.row = {
            "qid": "8",
            "history": [
                {"id": "52", "correct": True},
                {"id": "65", "correct": None},
                {"id": "79", "correct": False},
            ],
        }
        self.good = {
            "demo": "你之前答对了『按底和高求面积』这道题。现在能在图上画出高吗？",
            "notes": "记录[52]『按底和高求面积』答对。不要说你上次画了图。请学生指出底边。",
        }

    def test_history_is_card_specific(self):
        for claim in (
            "记录[52]『按底和高求面积』答错。",
            "记录[65]『求周长』答对。",
            "[79] 当时作答正确。",
            "记录[77]『求周长』仅引用题意。",
            "记录[8]『求周长』答对。",
        ):
            with self.subTest(claim=claim):
                result = flags(self.row, dict(self.good, notes=claim))
                self.assertEqual(result["demo"], [])
                self.assertTrue(result["notes"][0].startswith("H "))

    def test_supported_and_weak_question(self):
        for claim in (
            self.good["notes"],
            "记录[65]『求周长』仅引用题意。",
            "[79] 那次作答错误。",
            "[79] 没做对。",
            "本题[8]先看高和哪条底垂直。",
        ):
            with self.subTest(claim=claim):
                self.assertEqual(flags(self.row, dict(self.good, notes=claim)), {"demo": [], "notes": []})

    def test_unnumbered_recap(self):
        row = dict(self.row, history=[{"id": "52", "correct": None}])
        topic = {"demo": "你之前做过『求面积』这道题。", "notes": "记录[52]『求面积』仅引用题意。"}
        self.assertEqual(flags(row, topic), {"demo": [], "notes": []})
        self.assertTrue(flags(row, self.good)["demo"][0].startswith("H "))
        self.assertTrue(flags(dict(row, history=[]), topic)["demo"][0].startswith("H "))

    def test_unsupported_claims(self):
        for kind, claim in (
            ("P", "你上次画了线段图。"),
            ("P", "你之前很快算出了结果。"),
            ("P", "当时你用了乘法。"),
            ("P", "你错在忘记单位。"),
            ("S", "说明你对图形公式有印象。"),
            ("S", "你已经掌握了乘法。"),
            ("A", "所以选B。"),
            ("A", "正确答案是 **３**。"),
            ("M", "3−5=2。"),
            ("M", "因此，6÷0=6。"),
            ("M", "0.3 × 4 = 12。"),
            ("U", "   "),
            ("U", "<|im_end|>"),
        ):
            with self.subTest(claim=claim):
                result = flags(self.row, dict(self.good, demo=claim))
                self.assertEqual(result["notes"], [])
                self.assertTrue(result["demo"][0].startswith(kind + " "))

    def test_instructions_questions_and_math(self):
        for claim in (
            "请你用画图法试试看。你上次用了什么方法呢？",
            "你是怎么做的？如果你用了加法，请检查单位。",
            "不能说学生已经掌握公式。",
            "别直接选A，先比较长短。",
            "你认为答案是几？",
            "0.1 + 0.2 = 0.3。3 − 5 = −2。6 ÷ 2 = 3。",
            "1+2×3=7。5−5×5=−20。3÷2=1……1。",
            "验证一下，5 × 2 = 8 吗？",
        ):
            with self.subTest(claim=claim):
                self.assertEqual(flags(self.row, dict(self.good, demo=claim)), {"demo": [], "notes": []})


if __name__ == "__main__":
    unittest.main()
