import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.experiments.diagnosis_probe import eval_official_labels as evaluation
from scripts.experiments.diagnosis_probe import official_labels as data
from scripts.experiments.diagnosis_probe import train_official_labels as train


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
