import json
import tempfile
import unittest
from pathlib import Path

from pa_opsd_collator import standard_solution_messages
from scripts.experiments.gold_evidence_first.data import (
    MEMORY_FIRST,
    group_metadata,
    reorder_target,
)
from scripts.experiments.gold_evidence_first.metrics import paired
from scripts.experiments.gold_evidence_first.repartition import promote_groups
from scripts.experiments.gold_evidence_first.resume_repartition import resumable_lines
from scripts.experiments.gold_evidence_first.run import check_teacher_report
from scripts.experiments.gold_evidence_first.teacher_context import compact_history


class GoldEvidenceFirstTests(unittest.TestCase):
    def test_repartition_selects_exact_count_without_splitting_connected_cases(self):
        records = [
            {"sample_id": key, "uid": uid, "qid": qid, "stem_hash": None, "history_hash": None}
            for key, uid, qid in (
                ("a", "one", "10"), ("b", "one", "11"), ("c", "two", "11"),
                ("d", "three", "12"), ("e", "three", "13"), ("f", "four", "14"),
            )
        ]
        self.assertEqual(promote_groups(records, 4), {"a", "b", "c", "f"})
        with self.assertRaises(ValueError):
            promote_groups(records[:-1], 1)

    def test_inference_resume_retains_official_outputs_and_retries_transport_errors(self):
        kept = [
            b'{"_key":"a","diagnosis":"Recall Failure","reason":"complete"}\n',
            b'{"_key":"b","diagnosis":"","reason":"ERROR: RuntimeError: invalid_output_after_retries:"}\n',
        ]
        infrastructure = b'{"_key":"c","diagnosis":"","reason":"ERROR: timeout"}\n'
        with tempfile.TemporaryDirectory() as directory:
            prediction = Path(directory) / "partial.jsonl"
            prediction.write_bytes(kept[0] + infrastructure + kept[1] + b'{"_key":"d"')
            self.assertEqual(resumable_lines(prediction, ["a", "b", "c", "d"]), b"".join(kept))
            prediction.write_bytes(kept[0] + kept[0])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                resumable_lines(prediction, ["a", "b"])

    def test_serialized_target_starts_with_memory_and_preserves_values(self):
        target = {"diagnosis": "Procedural Error", "reason": "reason", "strategy": "strategy",
                  "content": "feedback", "memory": [{"id": "Q1", "answer": "answer"}]}
        messages = [{"role": "system", "content": "task"}, {"role": "user", "content": "history"}]
        row = {"messages": [*messages, {"role": "assistant", "content": json.dumps(target)}]}
        revised = reorder_target(row, MEMORY_FIRST)
        self.assertEqual(revised["messages"][:2], messages)
        written = json.loads(revised["messages"][2]["content"])
        self.assertEqual(tuple(written), MEMORY_FIRST)
        self.assertEqual(written, target)
        self.assertEqual(next(iter(json.loads(row["messages"][2]["content"]))), "diagnosis")

    def test_group_identity_uses_current_question_and_bound_history(self):
        user = ("### INTERACTION HISTORY\n[99]\nhistory\n\n"
                "### CURRENT QUESTION\n[12]\nA question\n知识点: K\n\n### MEMORY QUERIES\nQ1")
        row = {"sample_id": "student||" + "a" * 64,
               "messages": [{"content": "task"}, {"content": user}]}
        meta = group_metadata(row)
        self.assertEqual((meta["uid"], meta["qid"]), ("student", "12"))
        self.assertIsNotNone(meta["history_hash"])

    def test_teacher_solution_preserves_history_and_student_prompt(self):
        student = [{"role": "system", "content": "task"}, {"role": "user", "content": "history"}]
        teacher = standard_solution_messages(
            student, {"standard_answer": ["12"], "analysis": "example"}, include_guidance=False)
        self.assertEqual(student[1]["content"], "history")
        self.assertEqual(student[0], teacher[0])
        self.assertTrue(teacher[1]["content"].startswith("history\n\n"))
        self.assertIn('"standard_answer": ["12"]', teacher[1]["content"])
        self.assertNotIn("Use the worked solution", teacher[1]["content"])

    def test_no_opsd_with_smoke_or_different_anchor_teacher_result(self):
        report = {"manifest_sha256": "bundle", "adapter": "anchor", "rows": 140,
                  "smoke": False, "teacher_gain": True}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            check_teacher_report(path, "bundle", "anchor")
            with self.assertRaises(ValueError):
                check_teacher_report(path, "bundle", "anchor", "opsd_compact")
            path.write_text(json.dumps({**report, "teacher_arm": "gkd_frozen", "teacher_pin_sha256": "x"}),
                            encoding="utf-8")
            check_teacher_report(path, "bundle", "anchor", "gkd_frozen", "x")
            with self.assertRaises(ValueError):
                check_teacher_report(path, "bundle", "anchor", "gkd_frozen", "y")
            with self.assertRaises(ValueError):
                check_teacher_report(path, "bundle", "another_anchor")
            path.write_text(json.dumps({**report, "smoke": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                check_teacher_report(path, "bundle", "anchor")

    def test_compact_teacher_preserves_all_date_records_and_ambiguous_scope_falls_back(self):
        records = [f"[{qid}]\nexercise\n知识点: topic{qid}\n时间: 2021-05-{day:02}T00:00:00\n结果: 正确"
                   for qid, day in enumerate([1, 1, *range(2, 16)], 1)]
        prompt = ("### INTERACTION HISTORY\n" + "\n\n".join(records)
                  + "\n\n### CURRENT QUESTION\n[99]\ncurrent\n知识点: new\n时间: 2021-05-16T00:00:00"
                  + "\n\n### MEMORY QUERIES\n- Q1: 记录[1]提到了什么？\n- Q2: 2021年5月1日有几道？\n"
                  "- Q3: 2021-05-02 有错误吗？")
        student = [{"role": "system", "content": "task"}, {"role": "user", "content": prompt}]
        teacher, audit = compact_history(student)
        self.assertFalse(audit["fallback"])
        self.assertEqual(audit["memory_positions"], [1, 2, 3])
        self.assertEqual(student[1]["content"], prompt)
        self.assertIn(records[1], teacher[1]["content"])
        self.assertNotIn(records[4], teacher[1]["content"])
        self.assertEqual(teacher[1]["content"].split("### CURRENT QUESTION")[1],
                         prompt.split("### CURRENT QUESTION")[1])
        for ambiguous in ("最近", "[1]到[16]", "（如[1]）", "[1]等"):
            unknown = [student[0], {**student[1], "content": prompt.replace("2021-05-02", ambiguous)}]
            self.assertEqual(compact_history(unknown), (unknown, {"fallback": True, "history_records": 16}))

    def test_score_pairs_require_the_same_reference(self):
        left = [{"sample_id": "q1", "diagnosis_gold": "Recall Failure", "diagnosis": None}]
        right = [{**left[0], "diagnosis": "Recall Failure"}]
        self.assertEqual(paired(left, right)["right_only"], 1)
        with self.assertRaises(ValueError):
            paired(left, [{**right[0], "sample_id": "q2"}])
