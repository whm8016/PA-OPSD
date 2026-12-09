import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.experiments.diagnosis_probe import eval_official_labels as evaluation
from scripts.experiments.diagnosis_probe import fixed_official_prefix as fixed
from scripts.experiments.diagnosis_probe import official_labels as data
from scripts.experiments.diagnosis_probe import summarize_official_labels as summary
from scripts.experiments.diagnosis_probe import train_official_labels as train
from scripts.experiments.longtutor_reeval import judge_provider


class CharacterTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "".join(m["role"] + ">" + m["content"] + "\n" for m in messages) + (
            "assistant>" if add_generation_prompt else ""
        )

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class ProtocolTests(unittest.TestCase):
    def test_judge_defaults_to_bupt_and_ignores_personal_keys(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "old", "OPENAI_API_KEY": "old"}, clear=True):
            provider = judge_provider.judge_provider()
            self.assertEqual(provider.url, "https://myai.bupt.edu.cn/llm-gw/v1")
            self.assertEqual(provider.model, "deepseek-v4-flash")
            with self.assertRaisesRegex(RuntimeError, "BUPT_API_KEY"):
                provider.key()
            with self.assertRaises(RuntimeError):
                judge_provider.historical_direct_key()
            with patch.dict(os.environ, {"BUPT_API_KEY": "new"}):
                self.assertEqual(provider.key(), "new")
            with patch.dict(os.environ, {"OPSD_EVAL_PROVIDER": "deepseek"}):
                with self.assertRaises(ValueError):
                    judge_provider.judge_provider()
                with self.assertRaises(RuntimeError):
                    judge_provider.historical_direct_key()

    def test_judge_call_log_counts_failed_attempts_without_error_details(self):
        client = Mock()
        response = Mock(id="request-id", model="deepseek-v4-flash")
        response.usage.model_dump.return_value = {"total_tokens": 10}
        client.chat.completions.create.side_effect = [TimeoutError("private detail"), response]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "judge_calls.jsonl"
            judge_provider.log_judge_calls(client, path)
            with self.assertRaises(TimeoutError):
                client.chat.completions.create()
            self.assertIs(client.chat.completions.create(), response)
            self.assertEqual(
                list(data.archive.rows(path)),
                [
                    {"error": "TimeoutError"},
                    {"response_id": "request-id", "model": "deepseek-v4-flash", "usage": {"total_tokens": 10}},
                ],
            )

    def test_balancing_and_train_prefix_boundaries(self):
        labels = list(data.archive.LABELS)
        rows = [{"gold": label, "input_ids": [17, 20, i, 9], "label_start": 2, "sample_id": str(j)}
                for j, i in enumerate([0, 0, 0, 1, 2, 3]) for label in [labels[i]]]
        weights = train.balanced_weights(rows)
        for label in labels:
            self.assertAlmostEqual(sum(weights[r["gold"]] for r in rows if r["gold"] == label), 1.5)
        with self.assertRaises(ValueError):
            train.balanced_weights(rows[:3])
        audit = [{"sample_id": r["sample_id"], "blank_failure_prefix": False} for r in rows]
        with patch.object(fixed, "load_inputs", return_value=rows), patch.object(data.archive, "rows", return_value=audit):
            cases, gold = fixed.train_cases(Path("."), smoke=True)
        self.assertEqual(len(cases), 4)
        for key, prefix, candidates, _ in cases:
            self.assertEqual(prefix, [17, 20])
            self.assertEqual(candidates, {label: [i, 9] for i, label in enumerate(labels)})
            self.assertIn(gold[key], labels)

    def test_weighted_comparison_pins_predictions_and_applied_coefficients(self):
        counts = dict(zip(("Procedural Error", "Recall Failure", "Conceptual Gap", "Transfer Deficit"),
                          (213, 88, 76, 43), strict=True))
        weights = train.balanced_weights([{"gold": k} for k, n in counts.items() for _ in range(n)])
        config = {"class_counts_full_train": counts, "class_weights": weights}
        summary.check_weighted_comparison(config, summary.ORIGINAL_PREDICTION)
        with self.assertRaisesRegex(ValueError, "archived"):
            summary.check_weighted_comparison(config, "regenerated")
        config["class_weights"]["Conceptual Gap"] = 1
        with self.assertRaisesRegex(ValueError, "per-class"):
            summary.check_weighted_comparison(config, summary.ORIGINAL_PREDICTION)

    def test_allocator_default_and_torch27_override(self):
        old, new = "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"
        default = "expandable_segments:True,garbage_collection_threshold:0.8"
        for env, expected in [
            ({}, default),
            ({new: "expandable_segments:False"}, "expandable_segments:False"),
            ({old: "backend:native"}, "backend:native"),
            ({old: "backend:native", new: "backend:cudaMallocAsync"}, "backend:native"),
        ]:
            original = env.copy()
            self.assertEqual(train.configure_training_allocator(env)[old], expected)
            self.assertEqual(env, {**original, old: expected})

    def test_repeated_interruptions_keep_each_distinct_fragment(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pred.jsonl"
            complete = b'{"_key":"a"}\n'
            for fragment in (b'{"one"', b'{"two"'):
                path.write_bytes(complete + fragment)
                data.archive.recover_prediction_tail(path)
                self.assertEqual(path.read_bytes(), complete)
            fragments = list(path.parent.glob("*.interrupted.fragment"))
            self.assertCountEqual([p.read_bytes() for p in fragments], [b'{"one"', b'{"two"'])

    def test_resume_retries_only_service_failures_and_preserves_original(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pred.jsonl"
            rows = [
                {"_key": "a", "diagnosis": "", "reason": "ERROR: RuntimeError: invalid_output_after_retries:"},
                {"_key": "b", "diagnosis": "", "reason": "ERROR: ConnectionError: endpoint unavailable"},
                {"_key": "c", "diagnosis": "Procedural Error", "reason": "ok"},
            ]
            data.archive.write_rows(path, rows)
            original = path.read_bytes()
            for _ in range(2):
                evaluation.recover_generation(path, ["a", "b", "c"])
            self.assertEqual(list(data.archive.rows(path)), [rows[0], rows[2]])
            self.assertEqual([p.read_bytes() for p in path.parent.glob("*.service-failure.jsonl")], [original])

    def test_all_invalid_smoke_stops_but_official_failures_remain_in_full(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pred.jsonl"
            rows = [
                {"_key": k, "diagnosis": "", "reason": "ERROR: RuntimeError: invalid_output_after_retries:"}
                for k in ("a", "b")
            ]
            data.archive.write_rows(path, rows)
            with self.assertRaisesRegex(ValueError, "smoke reply failed"):
                evaluation.scale.check_predictions(path, ["a", "b"], require_valid_smoke=True)
            evaluation.scale.check_predictions(path, ["a", "b"])
            rows[1].update(diagnosis="Procedural Error", reason="model response")
            data.archive.write_rows(path, rows)
            evaluation.scale.check_predictions(path, ["a", "b"], require_valid_smoke=True)

    def test_only_top_level_value_is_selected(self):
        t = CharacterTokenizer()
        for label in data.archive.LABELS:
            row = data.encode(
                t,
                [{"role": "system", "content": label}, {"role": "user", "content": label}],
                [{"id": "Q1", "answer": json.dumps({"diagnosis": label})}],
                label,
            )
            self.assertEqual(t.decode(row["input_ids"][row["label_start"] :]), label)
            self.assertIn("diagnosis", t.decode(row["input_ids"][: row["label_start"]]))
            self.assertGreater(row["label_start"], row["prompt_tokens"])

    def test_generation_headroom_fails_instead_of_truncation(self):
        with patch.object(data, "LIMIT", 3010), self.assertRaisesRegex(ValueError, "context"):
            data.encode(
                CharacterTokenizer(), [{"role": "user", "content": "long history"}], [], "Procedural Error"
            )

    def test_failure_memory_and_swapped_success_ids(self):
        row = {"diagnosis": "", "memory": [{"answer": ""} for _ in range(3)]}
        items, failed = data.memory_prefix(row)
        self.assertTrue(failed)
        self.assertEqual([m["id"] for m in items], ["Q1", "Q2", "Q3"])
        row.update(diagnosis="Procedural Error", memory=items[::-1])
        with self.assertRaisesRegex(ValueError, "alignment"):
            data.memory_prefix(row)

    def test_extra_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "model.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "override"):
                train.check_base_directory(folder)

    def test_smoke_adapter_cannot_enter_formal_generation(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", PYTHONHASHSEED="0"):
            folder = Path(temp)
            data.archive.write_json(folder / "receipt.json", {"config": {"smoke": True}})
            with (
                patch.object(evaluation, "dev_inputs", return_value={}),
                self.assertRaisesRegex(ValueError, "full 420"),
            ):
                evaluation.infer(folder, folder, folder, folder, folder, 8000)


class GradientTests(unittest.TestCase):
    def test_fit_applies_weights_before_accumulation(self):
        import torch

        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.data.fill_(1)
        labels = list(data.archive.LABELS)
        rows = [{"sample_id": str(i), "gold": label, "factor": i + 1} for i, label in enumerate(labels)]
        weights = dict(zip(labels, (0.5, 2., 1., 1.5), strict=True))
        expected = sum(weights[r["gold"]] * r["factor"] for r in rows) / train.ACCUM
        with tempfile.TemporaryDirectory() as temp, patch.object(
            train, "label_loss", side_effect=lambda m, r, *_: m.weight.sum() * r["factor"]
        ):
            train.fit(model, rows, torch.device("cpu"), Path(temp), offload=False, weights=weights)
            step, = data.archive.rows(Path(temp) / "steps.jsonl")
        self.assertAlmostEqual(step["grad_norm_before_clip"], expected)
        self.assertAlmostEqual(step["mean_objective"], expected)
        self.assertAlmostEqual(step["mean_loss"], 2.5)

    def test_sparse_loss_and_gradients_match_full_causal_reference(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(42)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=48,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
            )
        ).eval()
        ids = [3, 4, 5, 6, 7, 8, 9]
        inputs = torch.tensor([ids])
        got = train.label_loss(model, {"input_ids": ids, "label_start": 4}, torch.device("cpu"), False)
        reference = torch.nn.functional.cross_entropy(model(inputs).logits[0, 3:-1], inputs[0, 4:])
        a = torch.autograd.grad(got, model.get_input_embeddings().weight)[0]
        b = torch.autograd.grad(reference, model.get_input_embeddings().weight)[0]
        torch.testing.assert_close(got, reference)
        torch.testing.assert_close(a, b)

    def test_one_optimizer_step_and_effective_lora_norm(self):
        import torch

        try:
            from peft import LoraConfig, get_peft_model
        except ImportError:
            self.skipTest("PEFT is required for the CPU adapter integration test")
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(42)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=48,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
            )
        )
        model = get_peft_model(
            model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=list(train.TARGETS))
        )
        self.assertTrue(all(v["frobenius"] == 0 for v in train.update_norms(model).values()))
        frozen = model.get_input_embeddings().weight.detach().clone()
        rows = [{"input_ids": [2, 3, 4, 5, i + 6], "label_start": 3, "sample_id": str(i)} for i in range(4)]
        with tempfile.TemporaryDirectory() as temp:
            train.fit(model, rows, torch.device("cpu"), Path(temp), offload=False)
            log = list(data.archive.rows(Path(temp) / "steps.jsonl"))
            self.assertEqual(len(log), 1)
            self.assertGreater(log[0]["grad_norm_before_clip"], 0)
        torch.testing.assert_close(frozen, model.get_input_embeddings().weight, atol=0, rtol=0)
        norms = train.update_norms(model)
        self.assertEqual(len(norms), 7)
        for name, value in norms.items():
            layer = model.get_submodule(name)
            update = (
                layer.lora_B["default"].weight.double()
                @ layer.lora_A["default"].weight.double()
                * layer.scaling["default"]
            )
            self.assertGreater(value["frobenius"], 0)
            self.assertAlmostEqual(value["frobenius"], update.norm().item(), places=10)


if __name__ == "__main__":
    unittest.main()
