import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("sklearn"), "requires scikit-learn")
class TimestampFeatures(unittest.TestCase):
    def test_official_prefix_keeps_ties_and_strict_retains_earlier_millisecond(self):
        from scripts.experiments.study_cards.time_boundary import matrix_row

        def event(qid, ms, result):
            return f"[{qid}]\n求面积。\n知识点: 面积\n时间: 2020-01-01T00:00:00.{ms}\n结果: {result}"

        prefix = "\n\n".join([event(1, "101", "错误"), event(2, "102", "正确")])
        message = (
            "### INTERACTION HISTORY\n"
            + prefix
            + "\n\n### CURRENT QUESTION\n"
            + event(3, "102", "错误")
            + "\n\n### MEMORY QUERIES\n"
        )
        row = {"messages": [{}, {"content": message}]}
        _, official, _ = matrix_row(row, "official")
        _, strict, _ = matrix_row(row, "strict")
        self.assertEqual(official["同刻相关正确数"], 1)
        self.assertEqual(official["其中答对次数"], 1)
        self.assertEqual(strict["当前题之前的记录数"], 1)
        self.assertEqual(strict["其中答对次数"], 0)

    def test_raw_timestamp_round_trip_retains_milliseconds(self):
        from datetime import datetime, timezone

        from scripts.experiments.study_cards.time_boundary import compact

        event = {
            "qid": "19",
            "date": datetime(1970, 1, 2, 1, 0, 0, 789000, tzinfo=timezone.utc),
            "result": "正确",
        }
        self.assertEqual(compact(event), ("19", 1, 90000789))
