import json
import tempfile
import unittest
from pathlib import Path

from scripts.experiments.action_distillation import prepare_history_comparison as prep
from scripts.experiments.action_distillation import score_history_comparison as scoring


def event(qid, hour, outcome):
    return f"[{qid}]\n题面\n知识点: 数,方程\n时间: 2026-01-01T{hour}:00:00\n结果: {outcome}"


class HistoryMaterialTests(unittest.TestCase):
    def test_time_cutoff_and_record_provenance(self):
        current = event("4", "12", "错误")
        past = [
            event("1", "10", "错误"),
            event("2", "11", "正确"),
            event("3", "12", "错误"),
        ]
        stats, records = prep.sources(current, past)
        self.assertEqual(stats["当前题之前的记录数"], 2)
        self.assertEqual(stats["其中正确率"], 0.5)
        self.assertEqual([r["raw"] for r in records], [past[1], past[0]])
        with self.assertRaisesRegex(ValueError, "history time"):
            prep.sources(current, [event("5", "13", "正确")])

    def test_same_outputs_share_one_blind_rating_and_context_is_verified(self):
        dev = {
            str(i): {
                "public": "题目",
                "solution": "标准解",
                "image": False,
                "qid": str(i),
                "gold": scoring.LABELS[i % 4],
            }
            for i in range(32)
        }
        panel = list(dev)
        by = {
            a: {k: {"text": "共同的首步", "diagnosis": "R"} for k in panel}
            for a in scoring.ARMS
        }
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "review"
            scoring.blind(out, dev, panel, by)
            key = scoring.gold.read_json(out / "key.json")
            self.assertEqual(len(key), 32)
            (out / "ratings.json").write_text(json.dumps(dict.fromkeys(key, "U")))
            scoring.report(out, dev, panel, by)
            summary = scoring.gold.read_json(out / "comparison.json")
            self.assertEqual(summary["records"]["teaching"]["U"], 32)
            self.assertEqual(
                summary["paired_diagnosis"]["records_vs_statistics"]["wins"], 0
            )
            cases = list(scoring.gold.read_rows(out / "blind.jsonl"))
            cases[0]["reference_solution"] = "另一题"
            scoring.gold.write_rows(out / "blind.jsonl", cases)
            with self.assertRaisesRegex(ValueError, "context"):
                scoring.report(out, dev, panel, by)
