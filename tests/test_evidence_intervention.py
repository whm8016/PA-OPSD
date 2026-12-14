import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.experiments.opd_evolver import evidence_intervention as probe


def record(qid, tag, day, result="正确"):
    return f"[{qid}]\n填空: 题干\n知识点: {tag}\n时间: 2021-01-{day:02}T00:00:00\n结果: {result}"


class EvidenceInterventionTests(unittest.TestCase):
    def test_strict_public_pairs_and_matching(self):
        records = [record(1, "年龄", 12), record(2, "年龄", 9), record(3, "计数", 11),
                   record(4, "测量", 10), record(5, "年龄", 15), record(6, "统计", 2)]
        row = {"question_info": record(7, "年龄", 15), "history_info": records}
        pairs = probe.match_records(row, [100] * len(records))
        self.assertEqual({p["related"] for p in pairs}, {0, 1})
        self.assertEqual({p["control"] for p in pairs}, {2, 3})
        self.assertEqual(probe.match_records(dict(row, diagnosis="INVALID"), [100] * 6), pairs)
        self.assertEqual(probe.match_records(row, [100, 100, 200, 200, 100, 200]), [])
        bad = dict(row, history_info=[*records, record(8, "年龄", 16)])
        with self.assertRaisesRegex(ValueError, "future"):
            probe.match_records(bad, [100] * 7)

    def test_highlight_keeps_every_original_record(self):
        history = [f"record {i}" for i in range(199)]
        public = {"history_info": history, "question_info": "q"}
        selected = probe.highlighted(public, [130, 0])
        self.assertEqual(selected["history_info"][:-1], history)
        self.assertEqual(selected["history_info"][-1], probe.HEADING + "\nrecord 0\n\nrecord 130")
        self.assertEqual(len(public["history_info"]), 199)
        with self.assertRaises(ValueError):
            probe.highlighted(public, [1, 1])

    def test_run_bindings_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packet, out = root / "packet", root / "out"
            packet.mkdir()
            out.mkdir()
            probe.archive.write_json(packet / "plan.json", {
                "ids": ["one", "two"], "files": {}, "bundle": probe.evaluation.BUNDLE,
                "implementation": probe.archive.digest(Path(probe.__file__)),
            })

            def fake_infer(_inputs, _model, dest, *args, **kwargs):
                self.assertTrue(kwargs["include_base"])
                for name in probe.MODELS:
                    (dest / name).mkdir()
                    (dest / name / "official_2.jsonl").write_text("{}\n")

            with (patch.dict("os.environ", {"PYTHONHASHSEED": "0"}),
                  patch.object(probe.evaluation, "dev_inputs"), patch.object(probe.scale, "verify_runtime"),
                  patch.object(probe.data, "checked"), patch.object(probe.scale, "infer", side_effect=fake_infer) as infer):
                args = packet, out, root, root, root, 8000
                foreign = out / "foreign.jsonl"
                foreign.touch()
                with self.assertRaisesRegex(ValueError, "Unbound"):
                    probe.run(*args)
                foreign.unlink()
                probe.run(*args)
                probe.run(*args)
                self.assertEqual(infer.call_count, 2)
                (out / "related" / probe.STUDENT / "official_2.jsonl").write_text("changed")
                with self.assertRaisesRegex(ValueError, "has changed"):
                    probe.run(*args)
