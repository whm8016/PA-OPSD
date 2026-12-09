from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from scripts.experiments.opd_evolver import diagnosis_privilege_data as data
from scripts.experiments.opd_evolver import slow_cycle_data as shared


def example():
    prior = "[7]\n乘法\n知识点: 乘法\n时间: 2020-01-01T00:00:00\n结果: 正确"
    simultaneous = prior.replace("[7]", "[8]").replace("01-01", "01-02")
    blocks = [prior, simultaneous] + [
        prior.replace("[7]", f"[{k}]") for k in range(10, 207)
    ]
    current = simultaneous.replace("[8]", "[99]").replace("正确", "错误")
    return {
        "id": "a",
        "problem": "历史作答\n" + "\n\n".join(blocks) + "\n当前题\n" + current,
        "gold": shared.LABELS[0],
    }, prior


class PrivilegeInputs(TestCase):
    @skipUnless(find_spec("peft"), "Model dependencies required for the scorer module")
    def test_free_output_pairing_and_failure_denominator(self):
        from scripts.experiments.opd_evolver.diagnosis_privilege import (
            GOLD_COMPARISON,
            score,
        )

        with TemporaryDirectory() as root:
            dest = Path(root)
            dev = [{"id": str(i), "gold": shared.LABELS[i % 4]} for i in range(140)]
            shared.write_rows(dest / "dev.jsonl", dev)
            for arm in ("base", *data.ARMS):
                folder = dest / arm
                folder.mkdir()
                preds = [
                    {"_key": r["id"], "diagnosis": r["gold"]} for r in reversed(dev)
                ]
                if arm != "gold_evidence":
                    preds[0]["diagnosis"] = ""
                output = folder / "predictions.jsonl"
                shared.write_rows(output, preds)
                shared.save(
                    dest / f"official_{arm}.json",
                    {"directory": arm, "sha256": shared.digest(output)},
                )
            score(dest, dest)
            result = shared.read(dest / "scores.json")
            self.assertEqual(result["arms"]["gold"]["total"], 140)
            self.assertEqual(result["arms"]["gold"]["matrix"][-1][-1], 1)
            self.assertEqual(
                result["comparisons"]["gold_evidence_vs_gold"]["corrected"], 1
            )
            self.assertEqual(
                result["comparisons"]["gold_evidence_vs_gold"]["regressed"], 0
            )
            self.assertEqual(shared.rows(dest / "paired.jsonl")[-1]["id"], "139")
            preds = shared.rows(dest / "ce" / "predictions.jsonl")
            preds[1]["diagnosis"] = ""
            preds[0]["diagnosis"] = dev[-1]["gold"]
            (dest / "ce_recheck").mkdir()
            output = dest / "ce_recheck" / "predictions.jsonl"
            shared.write_rows(output, preds)
            shared.save(
                dest / "official_ce.json",
                {"directory": "ce_recheck", "sha256": shared.digest(output)},
            )
            score(dest, dest, eval_arms=GOLD_COMPARISON)
            result = shared.read(dest / "scores.json")
            self.assertEqual(set(result["arms"]), {"ce", "gold"})
            diff = result["comparisons"]["gold_vs_ce"]
            self.assertEqual(diff["corrected_ids"], ["138"])
            self.assertEqual(diff["regressed_ids"], ["139"])
            self.assertEqual(result["arms"]["gold"]["total"], 140)

    def test_citation_boundary_and_prompt_isolation(self):
        row, expected = example()
        facts = data.cited_facts(row["problem"], "见[7][7][8][99][9999]，未核实的推断")
        self.assertEqual(facts, [expected])
        self.assertEqual(
            [
                b.splitlines()[0]
                for b in data.cited_facts(
                    row["problem"], "题目[21]至[23]，数值（24, 25）"
                )
            ],
            ["[21]", "[22]", "[23]"],
        )
        row["facts"] = facts
        public = data.prompt(row, "public")
        self.assertEqual(data.prompt({"problem": row["problem"]}, "public"), public)
        self.assertEqual(data.prompt(row, "ce"), public)
        gold = data.prompt(row, "gold")[1]["content"]
        self.assertEqual(gold, public[1]["content"] + "\n训练参考诊断：" + row["gold"])
        self.assertEqual(
            data.prompt(row, "gold_evidence")[1]["content"],
            gold + "\n标注理由引用并经历史核对的记录：\n" + expected,
        )
        self.assertEqual(
            data.prompt(dict(row, facts=[]), "gold_evidence")[1]["content"], gold
        )

    def tiny_qwen(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=2,
                tie_word_embeddings=False,
            )
        )

        class Tok:
            eos_token_id = 2

            def apply_chat_template(self, messages, **kwargs):
                return messages[-1]["content"]

            def encode(self, text, **kwargs):
                return (
                    [4, 5]
                    + [7] * ("训练参考诊断：" in text)
                    + [9] * ("标注理由引用并经历史核对的记录：" in text)
                )

            def decode(self, ids):
                return "NONE"

        return model, Tok()

    @skipUnless(find_spec("peft"), "PEFT required for student update")
    def test_real_three_arm_updates(self):
        import torch

        from scripts.experiments.opd_evolver import diagnosis_privilege as exp
        from scripts.experiments.opd_evolver import slow_cycle as slow

        base, tok = self.tiny_qwen()
        model = slow.attach(base)
        init = {
            n: p.detach().cpu().clone()
            for n, p in model.named_parameters()
            if p.requires_grad
        }
        r, prior = example()
        records = [dict(r, facts=[prior]), dict(r, id="b", facts=[])]
        with TemporaryDirectory() as td:
            dest = Path(td)
            exp.matched_update(
                model,
                tok,
                records,
                dest,
                [10, 12, 13, 14],
                init,
                slow.v3.fresh_lora_hash(model),
            )
            runs = {a: shared.rows(dest / a / "steps.jsonl") for a in data.ARMS}
            self.assertEqual(len({tuple(rs[0]["rollout"]) for rs in runs.values()}), 1)
            self.assertEqual(len({tuple(rs[0]["student"]) for rs in runs.values()}), 1)
            self.assertNotEqual(
                runs["gold"][0]["teacher"], runs["gold_evidence"][0]["teacher"]
            )
            self.assertEqual(
                runs["gold"][1]["teacher"], runs["gold_evidence"][1]["teacher"]
            )
            for arm, steps in runs.items():
                scores = torch.tensor(steps[0]["student"])
                if arm == "ce":
                    self.assertIsNone(steps[0]["teacher"])
                    self.assertAlmostEqual(
                        steps[0]["ce"], -scores.log_softmax(0)[0].item()
                    )
                else:
                    t = torch.tensor(steps[0]["teacher"]).softmax(0)
                    self.assertAlmostEqual(
                        steps[0]["kl"],
                        (t * (t.log() - scores.log_softmax(0))).sum().item(),
                        places=6,
                    )
                receipt = shared.read(dest / arm / "receipt.json")
                self.assertTrue(receipt["teacher_fixed"])
                self.assertGreater(receipt["delta_l2"], 0)
                self.assertEqual(receipt["steps"], 1)

    @skipUnless(find_spec("peft"), "PEFT required for student update")
    def test_two_arm_smoke_stops_after_real_update_and_reloads_both(self):
        from scripts.experiments.opd_evolver import diagnosis_privilege as exp

        model, tok = self.tiny_qwen()
        row, _ = example()
        records = [dict(row, id=str(i), facts=[]) for i in range(3)]
        observed = {}

        def official_smoke(
            folder, arm_dir, model_dir, policy, tokenizer, *args, **kwargs
        ):
            observed[arm_dir.name] = exp.slow.v3.fresh_lora_hash(policy)
            self.assertFalse(kwargs["require_parse"])
            return {"total": 2, "matrix": [[0, 0, 0, 0, 2]]}

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = folder / "run"
            for name in ("dev", "update"):
                shared.write_rows(folder / f"{name}.jsonl", records)
            shared.write_rows(
                folder / "token_lengths.jsonl",
                [
                    {"id": r["id"], "lengths": {"gold": i}}
                    for i, r in enumerate(records)
                ],
            )
            shared.save(
                folder / "manifest.json",
                {"experiment": "diagnosis_privilege_v1", "files": {}},
            )
            with (
                patch.object(exp.provenance, "verified_base"),
                patch.object(
                    exp.torch.cuda, "get_device_name", return_value="CPU fixture"
                ),
                patch.object(exp.AutoTokenizer, "from_pretrained", return_value=tok),
                patch.object(
                    exp.AutoModelForCausalLM, "from_pretrained", return_value=model
                ),
                patch.object(exp.slow, "label_ids", return_value=[10, 12, 13, 14]),
                patch.object(exp.slow, "official_smoke", side_effect=official_smoke),
            ):
                exp.main(
                    [
                        "smoke",
                        "--data",
                        str(folder),
                        "--model",
                        str(folder),
                        "--out",
                        str(out),
                    ]
                )
            status = shared.read(out / "status.json")
            self.assertEqual(status["status"], "smoke_completed")
            self.assertEqual(status["official_readout"]["gold"]["valid_diagnoses"], 0)
            self.assertFalse((out / "ce").exists())
            self.assertFalse((out / "gold").exists())
            self.assertEqual(set(observed), set(exp.GOLD_COMPARISON))
            for arm, sha in observed.items():
                receipt = shared.read(out / "smoke" / arm / "receipt.json")
                self.assertEqual(sha, receipt["final"])
                self.assertEqual(receipt["steps"], 1)
                self.assertGreater(receipt["effective_lora_delta_frobenius"], 0)
