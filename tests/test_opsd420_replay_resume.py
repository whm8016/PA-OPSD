import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.experiments.diagnosis_probe import opsd_train_replay as replay


class ReplayResume(unittest.TestCase):
    def test_interrupted_public_predictions_resume(self):
        ids = ["a", "b", "c"]
        rows = [{"_key": k, "diagnosis": "Recall Failure", "reason": ""} for k in ids]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            packet = root / "packet"
            packet.mkdir()
            replay.archive.write_json(packet / "manifest.json", {"ids": ids, "files": {}})
            adapter = root / "adapter"
            adapter.mkdir()
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                (adapter / name).write_bytes(b"mock")
            out = root / "results"
            pred = out / replay.STUDENT / "official_420.jsonl"
            def interrupted(*args, **kwargs):
                pred.parent.mkdir(exist_ok=True)
                pred.write_bytes((json.dumps(rows[0]) + "\n").encode() + b'{"_key":')
                raise RuntimeError("interrupted")

            def resumed(*args, **kwargs):
                self.assertEqual(list(replay.archive.rows(pred)), rows[:1])
                replay.archive.write_rows(pred, rows)

            h = replay.archive.digest(adapter / "adapter_config.json")
            with patch.dict(os.environ, PYTHONHASHSEED="0"), patch.object(
                replay, "PACKET_SHA256", replay.archive.digest(packet / "manifest.json")
            ), patch.multiple(replay, CONFIG=h, WEIGHTS=h), patch.multiple(
                replay.data, COHORT=replay.data.cohort_hash(ids), HASHES={}
            ), patch.object(replay.scale, "verify_runtime"):
                args = (packet, out, root, adapter, 18049)
                with patch.object(replay.scale, "infer", side_effect=interrupted), self.assertRaisesRegex(
                    RuntimeError, "interrupted"
                ):
                    replay.generate(*args)
                with patch.object(replay.scale, "infer", side_effect=resumed) as infer:
                    replay.generate(*args)
                    replay.generate(*args)
                    self.assertEqual(infer.call_count, 1)
                self.assertEqual(list(replay.archive.rows(pred)), rows)
                pred.write_bytes(b"corrupted")
                with self.assertRaises(ValueError):
                    replay.generate(*args)
