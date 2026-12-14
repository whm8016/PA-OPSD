import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.experiments.study_cards import history_teacher as ht
from scripts.experiments.study_cards.content_opsd import teacher_messages


class HistoryProbe(unittest.TestCase):
    def test_only_correct_distinct_past(self):
        link = {"qid": "2", "past": "1", "bridge": "联系", "action": "尝试"}
        current = "[2]\n时间: 2021-01-02T00:00:00\n结果: 错误"
        old = "[1]\n时间: 2021-01-01T00:00:00\n结果: 正确"
        self.assertIn("[1]", ht.select([old], current, link))
        for hist in (
            [],
            [old, old],
            [old.replace("正确", "错误")],
            [old.replace("01-01", "01-02")],
            [old.replace("01-01", "01-03")],
        ):
            with self.assertRaises(ValueError):
                ht.select(hist, current, link)
        with self.assertRaises(ValueError):
            ht.select([old.replace("[1]", "[2]")], current, dict(link, past="2"))
        with self.assertRaises(ValueError):
            ht.select([old], current, dict(link, past="-"))
        self.assertIn("没有", ht.select([], current, dict(link, past="-")))

    def test_public_unchanged_and_only_linked_has_note(self):
        r = {
            "public": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "x"},
            ],
            "private": "secret",
            "example": "private example",
        }
        before = copy.deepcopy(r)
        v = ht.views(r, "specific")
        self.assertEqual(r, before)
        self.assertEqual(v["public"], before["public"])
        self.assertEqual(v["old"], teacher_messages(r, "step_reference"))
        self.assertEqual(tuple(v), ht.ARMS)
        for arm, chat in v.items():
            msg = chat[1]["content"]
            self.assertEqual("specific" in msg, arm == "linked")
            self.assertEqual(
                "private example" in msg, arm not in ("public", "instruction")
            )
        self.assertEqual(
            v["linked"][1]["content"], v["old_instruction"][1]["content"] + "\nspecific"
        )

    def test_fail_closed_for_duplicate_and_keep_empty_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows = [{"id": "one", "views": {"public": [{}, {"content": "x"}]}}]
            ht.data.write_json(d / "design.json", {})
            ht.data.write_json(
                d / "config.json", {"plan": ht.data.digest(d / "design.json")}
            )
            path = d / "responses.jsonl"
            values = [
                {"id": "one", "arm": a, "content": "", "tokens": [1]} for a in ht.ARMS
            ]
            with patch.object(ht, "validate", return_value=rows):
                for extra in ([values[0]], []):
                    ht.data.write_rows(path, values + extra)
                    ht.data.write_json(d / "done.json", {"sha": ht.data.digest(path)})
                    if extra:
                        with self.assertRaises(ValueError):
                            ht.blind(d, d, d / "bad")
                    else:
                        ht.blind(d, d, d / "ok")
                        blind = ht.data.read_jsonl(d / "ok/anonymous.jsonl")
                        self.assertEqual(list(blind[0]["outputs"].values()), [""] * 5)
                        self.assertEqual(
                            len(ht.data.read_jsonl(d / "ok/mapping.jsonl")), 5
                        )
