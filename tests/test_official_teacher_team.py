import json
import sys
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.experiments.teacher_team import official_team as team
from scripts.experiments.teacher_team import score_official_team as scoring


class TeamProtocolTests(unittest.TestCase):
    def test_active_service_must_match_pinned_bf16_command(self):
        model, bundle = Path("/model"), Path("/bundle")
        args = team.archive.base_service_args(model, bundle, 8020)
        listener = SimpleNamespace(
            status="LISTEN", laddr=SimpleNamespace(ip="127.0.0.1", port=8020), pid=44
        )
        for dtype in ("bfloat16", "float16"):
            actual = args.copy()
            actual[actual.index("--dtype") + 1] = dtype
            process = Mock()
            process.cmdline.return_value = ["python", "vllm", *actual]
            fake_process_table = SimpleNamespace(
                Process=Mock(return_value=process),
                net_connections=Mock(return_value=[listener]),
            )
            with (
                patch.dict(sys.modules, {"psutil": fake_process_table}),
                patch.object(
                    team, "urlopen", return_value=BytesIO(b'{"version":"0.9.2"}')
                ),
            ):
                if dtype == "bfloat16":
                    self.assertEqual(
                        team.verify_service(bundle, model, 8020)["pid"], 44
                    )
                else:
                    with self.assertRaisesRegex(ValueError, "BF16"):
                        team.verify_service(bundle, model, 8020)

    def setUp(self):
        self.request = {
            "model": team.archive.BASE_NAME,
            "temperature": 0,
            "max_completion_tokens": 3000,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "official schema"},
                {"role": "user", "content": "first history ... last history"},
            ],
        }
        self.keys = {
            team.prompt_hash(
                "official schema", "first history ... last history"
            ): "sample"
        }

    @staticmethod
    def answer(text):
        return SimpleNamespace(
            model=team.archive.BASE_NAME,
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content=text)
                )
            ],
        )

    def test_all_roles_get_the_same_public_history_and_final_raw_answer(self):
        saved = json.dumps(self.request)
        final = self.answer("malformed final, upstream must decide")
        create = Mock(
            side_effect=[self.answer("draft d"), self.answer("draft a"), final]
        )
        events = []
        self.assertIs(
            team.generate_turns(self.request, create, self.keys, events.append), final
        )
        for i, call in enumerate(create.call_args_list):
            kw = call.kwargs
            self.assertEqual(kw["messages"][0], self.request["messages"][0])
            user = kw["messages"][1]["content"]
            self.assertTrue(user.startswith(self.request["messages"][1]["content"]))
            self.assertEqual("draft d" in user, i >= 1)
            self.assertEqual("draft a" in user, i == 2)
            self.assertEqual("response_format" in kw, i == 2)
            self.assertEqual(kw["max_completion_tokens"], [512, 512, 3000][i])
        self.assertEqual([e["stage"] for e in events], [1, 2, 3])
        self.assertEqual(len({e["attempt"] for e in events}), 1)
        self.assertEqual(json.dumps(self.request), saved)

    def test_backend_failure_records_stage_and_propagates(self):
        events = []
        create = Mock(side_effect=[self.answer("d"), TimeoutError()])
        with self.assertRaises(TimeoutError):
            team.generate_turns(self.request, create, self.keys, events.append)
        self.assertEqual(events[-1]["error_type"], "TimeoutError")
        self.assertEqual(create.call_count, 2)

    def test_reject_changed_public_prompt_and_adapter(self):
        backend = Mock()
        with self.assertRaises(KeyError):
            team.generate_turns(self.request, backend, {}, Mock())
        with self.assertRaises(ValueError):
            team.generate_turns(
                dict(self.request, model="gold_sft"), backend, self.keys, Mock()
            )
        backend.assert_not_called()

    def test_paired_f1_with_blank_prediction_and_repeated_question(self):
        ids = list("abc")
        gold = {k: {"diagnosis": v} for k, v in zip(ids, ["C", "C", "P"])}
        predictions = [
            {k: {"diagnosis": v} for k, v in zip(ids, labels)}
            for labels in (["C", "", "C"], ["C", "C", "P"])
        ]
        metrics = [
            {
                k: {
                    "diagnosis_gold": gold[k]["diagnosis"],
                    "diagnosis_pred": p[k]["diagnosis"],
                    "diagnosis_correct": p[k] == gold[k],
                }
                for k in ids
            }
            for p in predictions
        ]
        _, result = scoring.paired(
            ids, {"a": "q1", "b": "q1", "c": "q2"}, gold, metrics, predictions
        )
        self.assertEqual(result["clusters"], 2)
        self.assertEqual(result["macro_f1"], [1 / 6, 1])
        self.assertEqual(result["wrong_to_right"], 2)
