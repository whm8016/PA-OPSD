import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from scripts.experiments.math_tutor_opd.benchmark import (
    check_deployment_template,
    generate,
)
from scripts.experiments.math_tutor_opd.benchmark_score import (
    REVISION,
    REWARD_REVISION,
    message_key,
    verified_scores,
)
from scripts.experiments.math_tutor_opd.prepare import group, valid_history
from scripts.experiments.math_tutor_opd.score import messages
from scripts.experiments.math_tutor_opd.strong_teacher import verify_release
from scripts.experiments.math_tutor_opd.train import (
    Experiment,
    control_gate,
    forward_kl,
    response_logits,
    reverse_kl,
)


class ReplyObjectiveTests(unittest.TestCase):
    def test_score_reuse_requires_two_matching_evaluator_inputs(self):
        def format_messages(_self, row, response):
            return [
                {"role": "user", "content": row["history"]},
                {"role": "assistant", "content": response},
            ]

        official = SimpleNamespace(
            PreferenceDataLoader=SimpleNamespace(_format_conversation=format_messages)
        )
        with TemporaryDirectory() as temp:
            p = Path(temp)

            def write(path, value):
                path.write_text(json.dumps(value), encoding="utf8")
                return hashlib.sha256(path.read_bytes()).hexdigest()

            def make(name, reply, reference_score):
                folder = p / name
                folder.mkdir()
                gen = folder / "generations"
                gen.mkdir()
                row = {
                    "group": "a",
                    "history": "student's history",
                    "generated_teacher_utterance": reply,
                    "ground_truth_response": {"text": "reference"},
                }
                rh = write(gen / "model.json", [row])
                ch = write(gen / "config.json", {"arms": ["model"], "input_sha256": "cases"})
                write(
                    folder / "model.json",
                    [
                        {
                            "group": "a",
                            "generated_score": 4.0,
                            "reference_score": reference_score,
                            "win": int(4 > reference_score),
                        }
                    ],
                )
                write(
                    folder / "status.json",
                    {
                        "state": "complete",
                        "reward_revision": REWARD_REVISION,
                        "benchmark_revision": REVISION,
                        "input_sha256": "cases",
                        "calls_external": 0,
                        "sources": {
                            "model": {
                                "generation_path": str(gen / "model.json"),
                                "response_sha256": rh,
                                "config_sha256": ch,
                            }
                        },
                    },
                )
                return folder

            one = make("one", "good start", 2.0)
            two = make("two", "please check", 2.0)
            self.assertEqual(verified_scores([one, one], official)[0], {})
            copy = make("copied-scoring-output", "good start", 2.0)
            self.assertEqual(verified_scores([one, copy], official)[0], {})
            scores, _ = verified_scores([one, two], official)
            expected = message_key(
                format_messages(None, {"history": "student's history"}, "reference")
            )
            changed = message_key(
                format_messages(None, {"history": "earlier history"}, "reference")
            )
            self.assertEqual(scores, {expected: 2.0})
            self.assertNotIn(changed, scores)
            wrong = make("wrong", "different reply", 3.0)
            with self.assertRaisesRegex(
                ValueError, "independent reward score mismatch"
            ):
                verified_scores([one, wrong], official)

    def test_reference_note_only_reaches_external_teacher(self):
        class TinyLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(max_position_embeddings=32)
                self.device = "cpu"
                self.project = torch.nn.Embedding(16, 16)
                self.seen = []

            def forward(self, input_ids, *, use_cache, logits_to_keep):
                self.seen.append(input_ids[0].tolist())
                return SimpleNamespace(
                    logits=self.project(input_ids)[:, -logits_to_keep:]
                )

        row = {
            "id": 1,
            "group": "exercise",
            "public": [4, 6],
            "privileged": [4, 14, 6],
            "swapped": [4, 13, 6],
            "chosen": [5, 2],
        }
        for variant in ("public", "privileged", "swapped"):
            exp = Experiment.__new__(Experiment)
            exp.net = TinyLM()
            exp.rows = {"update": [row]}
            exp.checkpointing = False
            exp.args = SimpleNamespace(
                lr=0.01,
                seed=1,
                rollout_tokens=2,
                kl_weight=1.0,
                strong_teacher_input=variant,
                strong_kl_direction="forward",
            )
            exp.sample = Mock(return_value=[8, 2])
            exp.external = Mock()
            exp.external.score.return_value = torch.zeros(2, 16)
            before = exp.net.project.weight.detach().clone()
            with TemporaryDirectory() as temp:
                exp.train_arm("strong", Path(temp))
                step = json.loads((Path(temp) / "steps.json").read_bytes())[0]
            exp.external.score.assert_called_once_with(row[variant], [8, 2])
            self.assertEqual(
                exp.net.seen, [row["public"] + [5, 2], row["public"] + [8, 2]]
            )
            self.assertEqual(step["teacher_input"], variant)
            expected = hashlib.sha256(
                json.dumps(row[variant]).encode("ascii")
            ).hexdigest()
            self.assertEqual(step["teacher_prefix_sha256"], expected)
            self.assertGreater(step["weighted_kl_adapter_grad_norm"], 0)
            self.assertFalse(torch.equal(before, exp.net.project.weight))

    def test_reverse_kl_uses_student_probabilities_and_freezes_teacher(self):
        student = torch.tensor([[0.1, 2.0, -1.0], [2.0, 1.0, -0.3]], requires_grad=True)
        teacher = torch.tensor([[2.0, -0.1, 1.0], [-1.0, 1.5, 0.4]], requires_grad=True)
        loss = reverse_kl(student, teacher)
        p = student.detach().softmax(-1)
        q = teacher.detach().softmax(-1)
        ratio = p.log() - q.log()
        by_prefix = (p * ratio).sum(-1, keepdim=True)
        torch.testing.assert_close(loss, by_prefix.mean())
        self.assertFalse(torch.isclose(loss, forward_kl(student, teacher)))
        loss.backward()
        torch.testing.assert_close(student.grad, p * (ratio - by_prefix) / p.shape[0])
        self.assertIsNone(teacher.grad)

    def test_native_training_requires_matching_generation_template(self):
        with self.assertRaisesRegex(ValueError, "native training protocol"):
            check_deployment_template("fixed", None)
        check_deployment_template("fixed", "fixed")
        check_deployment_template(None, None)

    def test_alternate_release_manifest_is_rejected_before_loading(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifest.json"
            manifest.write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(
                ValueError, "unexpected TutorRL release manifest"
            ):
                verify_release(root, manifest)

    def test_random_gate_preserves_source_exposure(self):
        rows = [
            {"group": f"{source}-{i}", "dataset": source, "gated": i < n}
            for source, n in (("a", 2), ("b", 0), ("c", 3))
            for i in range(3)
        ]
        control_gate(rows, 20261212)
        first = {r["group"]: r["random_gate"] for r in rows}
        rows.reverse()
        control_gate(rows, 20261212)
        self.assertEqual(first, {r["group"]: r["random_gate"] for r in rows})
        for source in ("a", "b", "c"):
            subset = [r for r in rows if r["dataset"] == source]
            self.assertEqual(
                sum(r["gated"] for r in subset), sum(r["random_gate"] for r in subset)
            )

    def test_negative_benchmark_batch_cannot_publish_empty_success(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "cases.json"
            data.write_text('[{"group":"one"}]', encoding="utf8")
            opts = SimpleNamespace(
                out=root / "generation",
                input=data,
                model=root,
                train=root,
                arms=["base"],
                batch=-1,
            )
            with self.assertRaisesRegex(ValueError, "positive batch"):
                generate(opts)
            self.assertIn("failed", (opts.out / "status.json").read_text())

    def test_only_causal_reply_positions(self):
        class Toy:
            device = "cpu"
            config = SimpleNamespace(max_position_embeddings=20)

            def __call__(self, input_ids, use_cache, logits_to_keep):
                logits = torch.nn.functional.one_hot(input_ids, 11).float()
                return SimpleNamespace(logits=logits[:, -logits_to_keep:])

        actual = response_logits(Toy(), [1, 2, 3], [7, 8, 9]).argmax(-1).tolist()
        self.assertEqual(actual, [3, 7, 8])

    def test_kl_per_reply_token_freezes_teacher(self):
        s = torch.tensor([[1.0, 0.0], [0.0, 0.0]], requires_grad=True)
        t = torch.tensor([[0.0, 1.0], [1.0, 0.0]], requires_grad=True)
        loss = forward_kl(s, t)
        pt = t.softmax(-1).detach()
        expected = (pt * (pt.log() - s.log_softmax(-1))).sum(-1).mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        torch.testing.assert_close(s.grad, (s.detach().softmax(-1) - pt) / 2)
        self.assertIsNone(t.grad)

    def test_student_must_have_last_turn(self):
        self.assertEqual(
            group({"dialog_history": "Tutor: Find y.\nTeacher: Check.\nStudent: 8"}),
            "find y.",
        )
        self.assertFalse(
            valid_history(
                "Tutor: Find y.\nStudent: 8oz.\nMariana: Don has 8oz.\nTeacher: Great job, that is correct."
            )
        )
        self.assertTrue(
            valid_history(
                "Tutor: Find y.\nTeacher: How many are left?\nStudent: He has 19-7=12 nickels left."
            )
        )

    def test_role_boundary_and_eval_only_solution(self):
        history = "Tutor: Find x.\nStudent: 5\nTeacher: Why?\nStudent: I multiplied."
        row = {
            "public": "instruction\n\n[Dialog History]\n"
            + history
            + "\n\n[Next tutor response]\n",
            "privileged": "instruction\n\n[Gold solution to the task]\nSECRET\n\n[Next tutor response]\n",
        }
        self.assertEqual(group({"dialog_history": history}), "find x.")
        convo = messages(row, "Try again.")
        self.assertEqual(
            [m["role"] for m in convo],
            ["system", "user", "user", "assistant", "user", "assistant"],
        )
        self.assertEqual(convo[-1]["content"], "Try again.")
        self.assertNotIn("SECRET", row["public"])
        self.assertIn("SECRET", convo[1]["content"])
