import json
from contextlib import ExitStack, nullcontext
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch


class CharacterTokenizer:
    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def encode(self, text, **kwargs):
        return list(map(ord, text))


@skipUnless(find_spec("peft"), "Requires model dependencies")
class OfficialOPSDTests(TestCase):
    def test_formal_resume_keeps_order_optimizer_and_dropout_rng(self):
        import torch

        from scripts.experiments.action_distillation import mlp, provenance
        from scripts.experiments.diagnosis_probe import official_opsd_smoke as train

        rows = [{"id": str(i)} for i in range(12)]
        model = None
        stop_at = None
        seen = []

        def student(*_):
            nonlocal model
            model = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.zeros_(model.weight)
            torch.manual_seed(42)
            return model

        def batch(m, opt, params, versions, tok, group, out, args, info, **flags):
            if group[0]["id"] == stop_at:
                raise RuntimeError("test interruption")
            seen.append(group[0]["id"])
            loss = (m.weight - torch.rand(1)).square().sum()
            loss.backward()
            opt.step()
            opt.zero_grad()
            return {"steps": 1, "supervised_rows": len(group)}

        with TemporaryDirectory() as folder, ExitStack() as stack:
            for obj, key, value in (
                (provenance, "verified_base", lambda *_: {"base_revision": "test"}),
                (train.baseline, "check_base_directory", lambda *_: None),
                (train.baseline, "new_student", student),
                (train.baseline, "update_norms", lambda m: {"w": {"frobenius": 0}}),
                (train.AutoTokenizer, "from_pretrained", lambda *a, **kw: None),
                (train, "load_records", lambda *_: rows),
                (train, "train_batch", batch),
                (mlp, "reduce_mlp_peak", lambda *a, **kw: None),
                (torch.backends.cuda, "enable_math_sdp", lambda *_: None),
                (torch.cuda, "get_rng_state", torch.get_rng_state),
                (torch.cuda, "set_rng_state", torch.set_rng_state),
                (train, "get_peft_model_state_dict", lambda m: m.state_dict()),
                (train, "set_peft_model_state_dict", lambda m, w: m.load_state_dict(w)),
            ):
                stack.enter_context(patch.object(obj, key, value))
            root = Path(folder)
            args = SimpleNamespace(
                formal=True, bundle=root, out=root / "full", model=root
            )
            train.run(args)
            reference = model.weight.detach().clone()
            seen.clear()
            stop_at = "4"
            args.out = root / "interrupted"
            with self.assertRaisesRegex(RuntimeError, "test interruption"):
                train.run(args)
            args.resume = args.out / "checkpoint.pt"
            args.out = root / "resumed"
            stop_at = None
            train.run(args)
            self.assertEqual(seen, ["0", "4", "8"])
            self.assertTrue(torch.equal(model.weight, reference))
            self.assertEqual(
                json.loads((args.out / "receipt.json").read_bytes())["steps"], 3
            )

    def test_budget_exhausted_inside_memory_has_no_target(self):
        from scripts.experiments.diagnosis_probe.official_opsd_smoke import (
            diagnosis_span,
        )

        tok = CharacterTokenizer()
        ids = tok.encode(
            '{"memory":[{"id":"Q1","answer":"5"},{"id":"Q2","answer":"2477, 2475'
        )
        self.assertIsNone(diagnosis_span(tok, ids, generation_limit=len(ids)))
        unicode_cut = tok.encode(r'{"memory":[{"id":"Q1","answer":"a\u00')
        self.assertIsNone(
            diagnosis_span(tok, unicode_cut, generation_limit=len(unicode_cut))
        )
        with self.assertRaises(ValueError):
            diagnosis_span(tok, ids, generation_limit=len(ids) + 1)
        for bad_prefix in (
            '{"memory":[{"id":?',
            '{"memory":[7,{"bad":"x',
            '{"memory":[{"id":"WRONG","answer":42},{"id":"Q2","answer":"1,2',
            '{"memory":[{"id":"Q1","answer":"__cutoff__","other":"x',
        ):
            malformed = tok.encode(bad_prefix)
            with self.assertRaises(ValueError):
                diagnosis_span(tok, malformed, generation_limit=len(malformed))

    def test_generated_memory_and_label_boundaries(self):
        from scripts.experiments.diagnosis_probe.official_opsd_smoke import (
            diagnosis_span,
        )

        tok = CharacterTokenizer()
        obj = {
            "memory": [
                {"id": f"Q{i}", "answer": "含有 diagnosis 的回答"} for i in (1, 2, 3)
            ],
            "diagnosis": "Conceptual Gap",
        }
        text = "```json\n" + json.dumps(obj, ensure_ascii=False) + "\n```"
        ids = tok.encode(text)
        a, b = diagnosis_span(tok, ids)
        self.assertEqual(tok.decode(ids[a:b]), obj["diagnosis"])
        obj["memory"] = []
        with self.assertRaises(ValueError):
            diagnosis_span(tok, tok.encode(json.dumps(obj)))

    def test_masked_panel_update_and_empty_panel_from_entry_point(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from scripts.experiments.action_distillation import provenance
        from scripts.experiments.diagnosis_probe import official_opsd_smoke as train

        tok = CharacterTokenizer()
        tok.eos_token_id = 0
        valid = tok.encode(
            json.dumps(
                {
                    "memory": [{"id": f"Q{i}", "answer": "?"} for i in range(1, 4)],
                    "diagnosis": "Conceptual Gap",
                }
            )
        )
        truncated = tok.encode(
            '{"memory":[{"id":"Q1","answer":"5"},{"id":"Q2","answer":"' + "1," * 80
        )
        tensor = torch.tensor

        def cpu_tensor(data, *args, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return tensor(data, *args, **kwargs)

        for label, responses in (
            ("partial", [truncated, valid, valid, valid]),
            ("evidence", [tok.encode('{"memory":[]}'), valid, valid, valid]),
            ("empty", [truncated] * 4),
        ):
            with (
                self.subTest(label=label),
                TemporaryDirectory() as folder,
                ExitStack() as stack,
            ):
                torch.manual_seed(42)
                qwen = Qwen2ForCausalLM(
                    Qwen2Config(
                        vocab_size=256,
                        hidden_size=16,
                        intermediate_size=32,
                        num_hidden_layers=1,
                        num_attention_heads=2,
                        num_key_value_heads=1,
                    )
                )
                model = get_peft_model(
                    qwen,
                    LoraConfig(task_type="CAUSAL_LM", r=2, target_modules=["q_proj"]),
                )
                root = Path(folder)
                args = SimpleNamespace(bundle=root, model=root, out=root / "run")
                prompt = tok.encode("history<|im_end|>\n<|im_start|>assistant\n")
                rows = [
                    {"id": str(i), "prompt_ids": prompt, "gold": g}
                    for i, g in enumerate(train.baseline.archive.LABELS)
                ]
                (root / "panel.jsonl").write_text(
                    "\n".join(map(json.dumps, rows)), encoding="utf8"
                )
                if label == "evidence":
                    import hashlib
                    from scripts.experiments.diagnosis_probe import online_evidence

                    args.evidence_targets = root / "targets.jsonl"
                    digest = hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
                    targets = [
                        {"id": str(i), "public_sha256": digest, "end_tokens": [0, 2, 5],
                         "positive": [1, 2] if i in (0, 2, 3) else []} for i in range(420)
                    ]
                    train.baseline.archive.write_rows(args.evidence_targets, targets)
                    stack.enter_context(patch.object(online_evidence, "TARGET_SHA",
                                                     train.baseline.archive.digest(args.evidence_targets)))
                replay = iter(responses)

                def generate(x, replay=replay, **kwargs):
                    return torch.cat((x, tensor([next(replay)])), dim=1)

                # Small vocabulary for the CPU model, including the private teacher note.
                stack.enter_context(
                    patch.object(
                        tok, "encode", lambda s, **kw: [min(ord(c), 255) for c in s]
                    )
                )
                for obj, name, value in (
                    (provenance, "verified_base", lambda *_: {"base_revision": "tiny"}),
                    (train.baseline, "check_base_directory", lambda *_: None),
                    (train.baseline, "new_student", lambda *_, student=model: student),
                    (train.AutoTokenizer, "from_pretrained", lambda *a, **k: tok),
                    (train, "GENERATION_LIMIT", len(truncated)),
                    (train, "sync_time", lambda: 0.0),
                    (torch, "tensor", cpu_tensor),
                    (model, "generate", generate),
                    (torch, "autocast", lambda *a, **k: nullcontext()),
                    (torch.autograd.graph, "save_on_cpu", lambda **kw: nullcontext()),
                    (torch.backends.cuda, "enable_math_sdp", lambda *_: None),
                    (torch.cuda, "reset_peak_memory_stats", lambda: None),
                    (torch.cuda, "max_memory_allocated", lambda: 0),
                    (torch.cuda, "get_device_name", lambda: "cpu"),
                ):
                    stack.enter_context(patch.object(obj, name, value))
                if label == "empty":
                    with self.assertRaisesRegex(RuntimeError, "zero updates"):
                        train.run(args)
                else:
                    # Reference: one joint backward, three real KL terms and one zero.
                    from scripts.experiments.action_distillation.v3 import action_kl

                    params = [p for p in model.parameters() if p.requires_grad]
                    terms = []
                    span = train.diagnosis_span(tok, valid)
                    for row in rows[1:]:
                        teacher = train.privileged(tok, prompt, row["gold"])
                        with torch.no_grad(), model.disable_adapter():
                            target = train.decision_logits(model, teacher, valid, *span)
                        scores = train.decision_logits(model, prompt, valid, *span)
                        term = action_kl(scores, target)
                        if label == "evidence" and row["id"] in ("2", "3"):
                            first, last = span
                            full = model(input_ids=tensor([prompt + valid[:last - 1]]),
                                         output_hidden_states=True, use_cache=False)
                            states = torch.nn.functional.normalize(full.hidden_states[-1][0].float(), dim=-1)
                            ptr = states[[0, 2, 5]] @ states[len(prompt) + first - 1]
                            term = term - 0.1 * (ptr / 0.1).log_softmax(dim=0)[[1, 2]].mean()
                        terms.append(term)
                    grads = torch.autograd.grad(sum(terms) / 4, params)
                    expected_norm = (
                        torch.cat([g.flatten() for g in grads]).norm().item()
                    )
                    train.run(args)
                receipt = json.loads((args.out / "receipt.json").read_bytes())
                cases = [
                    json.loads(s)
                    for s in (args.out / "steps.jsonl").read_bytes().splitlines()
                ]
                self.assertEqual([c["id"] for c in cases], [r["id"] for r in rows])
                self.assertEqual(receipt["loss_denominator"], 4)
                self.assertEqual(
                    receipt["missing_diagnosis_ids"],
                    ["0"] if label != "empty" else ["0", "1", "2", "3"],
                )
                self.assertEqual(
                    receipt["supervised_rows"], 3 if label != "empty" else 0
                )
                self.assertEqual(receipt["steps"], 1 if label != "empty" else 0)
                self.assertEqual((args.out / "adapter").exists(), label != "empty")
                if label == "evidence":
                    self.assertEqual(receipt["evidence_rows"], 2)
                    self.assertGreater(receipt["evidence_gradient_probe"]["unweighted_gradient_norm"], 0)
                    self.assertIsNone(cases[1]["evidence_nll"])
                    for log in cases[2:]:
                        self.assertEqual(log["query_index"], len(prompt) + span[0] - 1)
                        self.assertAlmostEqual(log["objective"], log["kl"] + 0.1 * log["evidence_nll"], places=5)
                if label != "empty":
                    self.assertAlmostEqual(
                        receipt["gradient_norm"],
                        expected_norm,
                        delta=expected_norm * 1e-4,
                    )
                    self.assertGreater(receipt["effective_lora_delta"], 0)
                    self.assertTrue(
                        receipt["teacher_fixed"] and receipt["reload_verified"]
                    )

    def test_privilege_added_only_to_user_prompt(self):
        from scripts.experiments.diagnosis_probe.official_opsd_smoke import privileged

        tok = CharacterTokenizer()
        public = tok.encode("当前题及历史<|im_end|>\n<|im_start|>assistant\n")
        teacher = privileged(tok, public, "Recall Failure")
        self.assertEqual(
            tok.decode(teacher).replace("\n训练参考诊断：Recall Failure", ""),
            tok.decode(public),
        )
