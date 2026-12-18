"""Synthetic state checks. No LongTutor data, private archives or network required."""
import importlib.util
from pathlib import Path
import unittest

MODULE = Path(__file__).resolve().parents[2] / "scripts/experiments/student_state_research/lookup.py"
spec = importlib.util.spec_from_file_location("public_lookup", MODULE)
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


def item(q, cluster, role="total", context="shop"):
    return dict(question_id=q, cluster=cluster, version=api.ITEM_VERSION,
                paths=["知识点 > 运算 > 合并", "题型 > 问题" + q],
                math=dict(op="sum", condition="direct", goal_key=role, context_group=context))


def row(i, q, time, correct):
    return dict(sample_id="demo", pos=i+1, i=i, q=q, t="2000-01-01T"+time, correct=correct)


class SyntheticHistory(unittest.TestCase):
    def setUp(self):
        self.items = {"1": item("1", "a"), "2": item("2", "b", context="school"),
                      "3": item("3", "c", role="term"), "4": item("4", "a")}
        self.events = [row(0, "2", "09:00:00", 1), row(1, "3", "09:00:00", 0),
                       row(2, "2", "09:00:01", 0), row(3, "4", "09:00:02.001", 1)]

    def state(self, history):
        return api.build_state("demo", "1", "2000-01-01T09:00:02.002", history, self.items)

    def test_strict_past_including_milliseconds(self):
        later = [row(4, "1", "09:00:02.002", 0), row(5, "2", "09:00:03", 1)]
        original = self.state(self.events)
        self.assertEqual(original["prefix_size"], 4)
        self.assertEqual(original, self.state(self.events + later))

    def test_first_answers_and_retries(self):
        st = self.state(self.events)
        stats = st["channels"]["overall"]
        self.assertEqual(stats["support_i"], [0, 3])
        self.assertEqual(stats["counter_i"], [1])
        self.assertEqual(stats["batch_correct_rate"], .75)
        self.assertAlmostEqual(stats["event_correct_rate"], 2/3)
        self.assertEqual(st["opposing_retries"], [{"question_id": "2", "events": [0, 2]}])
        self.assertIsNone(st["unsupported"]["step_mastery"])

    def test_paths_clusters_transfer_and_direction(self):
        ch = self.state(self.events)["channels"]
        self.assertEqual(ch["full_path"]["n_events"], 2)
        self.assertEqual(ch["same_cluster"]["support_i"], [3])
        self.assertEqual(ch["strict_transfer"]["support_i"], [0])
        self.assertEqual(ch["different_role"]["counter_i"], [1])
        self.items["1"]["math"] = None
        self.assertEqual(self.state(self.events)["channels"]["operation"]["missing_reason"],
                         "target_math_unknown")

    def test_reject_foreign_or_incomplete_history(self):
        with self.assertRaises(api.StateError):
            self.state(self.events[1:])
        with self.assertRaises(api.StateError):
            self.state([dict(self.events[0], sample_id="foreign")])


if __name__ == "__main__":
    unittest.main()
