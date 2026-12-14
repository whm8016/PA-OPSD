import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts.experiments.study_cards import frozen_base as experiment


def record(day, result="正确", tag="面积"):
    return f"[1]\n知识点: {tag}\n时间: 2021-04-{day:02}T10:00:00\n结果: {result}"


class StudyCardTests(unittest.TestCase):
    def test_history_boundary_missingness_and_ties(self):
        current = record(9)
        text, audit = experiment.study_card(
            current,
            [
                record(3),
                record(8, "错误"),
                record(9),
                record(2, tag="比例"),
                record(1, "未知"),
                record(3, "错误"),
            ],
        )
        self.assertEqual(set(audit["source_positions"]), {1, 2, 6})
        self.assertEqual(audit["excluded_same_time"], 1)
        self.assertIn("共3次，答对1次（33%）", text)
        self.assertIn("6.0天", text)
        self.assertIn("无法确定", text)
        self.assertIn("无数据", experiment.study_card(current, [record(9)])[0])
        self.assertIn(
            "连续2次均为错误",
            experiment.study_card(
                current, [record(6), record(8, "错误"), record(8, "错误")]
            )[0],
        )
        with self.assertRaisesRegex(ValueError, "future"):
            experiment.study_card(current, [record(10)])

    def test_gold_sentinel_and_history_integrity(self):
        class Prompt:
            def _sample_key(self, row):
                return "key"

            def _build_prompts(self, row, query):
                return "system", "### INTERACTION HISTORY\n" + "\n\n".join(
                    row["history_info"]
                ) + query["memory"][0]["query"]

        upstream = Prompt()
        sample = {
            "uid": "u",
            "_key": "key",
            "question_info": record(9),
            "history_info": [record(1)] * 199,
        }
        ref = {
            "memory": [{"query": "Q", "answer": "SECRET"}] * 3,
            "diagnosis": "SECRET",
        }
        sha = experiment.fingerprint(upstream._build_prompts(sample, ref))
        clean = experiment.public_pair(sample, ref, upstream, sha)
        mutated = experiment.public_pair(
            dict(sample, features="LEAK", related_history=["LEAK"]),
            dict(
                ref,
                diagnosis="CHANGED",
                memory=[{"query": "Q", "answer": "CHANGED"}] * 3,
            ),
            upstream,
            sha,
        )
        self.assertEqual(clean, mutated)
        self.assertEqual(clean[0]["history_info"][:-1], sample["history_info"])
        self.assertNotIn("SECRET", str(clean))

    def test_base_only_official_process_and_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, out = root / "packet", root / "out"
            bundle.mkdir()
            out.mkdir()
            ids = ["a", "b"]
            experiment.archive.write_json(bundle / "manifest.json", {"ids": ids})
            models = {
                "data": [
                    {
                        "id": experiment.archive.BASE_NAME,
                        "root": str(root),
                        "parent": None,
                    }
                ]
            }
            response = MagicMock()
            response.__enter__.return_value.read.return_value = json.dumps(
                models
            ).encode()
            server = MagicMock()
            server.poll.return_value = None

            def complete(args, **kwargs):
                self.assertEqual(kwargs["cwd"], bundle)
                self.assertIn("upstream/eval_ai_tutor.py", args)
                self.assertIn("queries.jsonl", args)
                self.assertIn("3000", args)
                path = args[args.index("--output") + 1]
                experiment.archive.write_rows(
                    path,
                    [
                        {
                            "_key": "b",
                            "reason": "ERROR: RuntimeError: invalid_output_after_retries:",
                            "diagnosis": "",
                        },
                        {"_key": "a", "reason": "", "diagnosis": "Recall Failure"},
                    ],
                )

            with (
                patch.object(experiment.scale, "urlopen", return_value=response),
                patch.object(experiment.scale.subprocess, "Popen", return_value=server),
                patch.object(experiment.scale.subprocess, "run", side_effect=complete),
            ):
                experiment.scale.infer(
                    bundle,
                    root,
                    out,
                    root / "python",
                    18062,
                    include_base=True,
                    base_only=True,
                    run_sizes=(2,),
                    tests="queries.jsonl",
                    require_valid_smoke=True,
                )
            self.assertNotIn(
                "--enable-lora", experiment.archive.read_json(out / "vllm_argv.json")
            )
            server.terminate.assert_called_once()

    def test_pacing_aborts_instead_of_scoring_a_gateway_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = MagicMock()
            submit = client.chat.completions.create
            submit.return_value = SimpleNamespace(choices=[])
            with (
                patch("openai.OpenAI", return_value=client),
                patch.object(experiment.time, "sleep"),
            ):
                wrapped = experiment.paced_judge(Path(tmp))
                with self.assertRaises(SystemExit):
                    wrapped.chat.completions.create()
                with self.assertRaisesRegex(SystemExit, "already stopped"):
                    wrapped.chat.completions.create()
            self.assertEqual(submit.call_count, 6)
