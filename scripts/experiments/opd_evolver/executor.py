"""Run the authors' AWM executor on LongTutor, with per-arm input and weight audits."""

import argparse
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("upstream", "model", "data", "score", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--arm", choices=("gold", "both"), required=True)
    p.add_argument("--count", type=int, default=4)
    p.add_argument(
        "--engineering-smoke",
        action="store_true",
        help="Explicitly allow a rejected tip only for the four-case update audit",
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    result = json.loads((a.score / "result.json").read_text())
    if a.count <= 0 or a.count > sum(
        1 for line in a.data.open(encoding="utf-8") if line.strip()
    ):
        raise ValueError("Invalid sample count")
    memory = a.score / ("memory" if result["accepted"] else "shadow_memory")
    skill = json.loads((memory / "tip_memory.json").read_text(encoding="utf-8"))[0][
        "content"
    ]
    if hashlib.sha256(skill.encode()).hexdigest() != result["skill_sha256"]:
        raise ValueError("Wrong skill")
    if a.engineering_smoke and a.count != 4:
        raise ValueError("Engineering smoke requires four cases")
    if not result["accepted"] and not a.engineering_smoke:
        raise ValueError(
            "Training requires an admitted skill or explicit --engineering-smoke"
        )
    manifest = json.loads((a.data.parent / "manifest.json").read_bytes())
    if (
        manifest.get("history_protocol") != "official_full_history_v1"
        or manifest["files"].get(a.data.name)
        != hashlib.sha256(a.data.read_bytes()).hexdigest()
        or result.get("input_manifest_sha256")
        != hashlib.sha256((a.data.parent / "manifest.json").read_bytes()).hexdigest()
    ):
        raise ValueError(
            "Score and training inputs must share the full-history manifest"
        )
    window = json.loads((a.model / "config.json").read_bytes())[
        "max_position_embeddings"
    ]
    upstream = a.upstream.resolve()
    # Upstream __init__ eagerly imports unrelated agent servers. Import the original
    # executor packages directly so a single-GPU executor need not start those services.
    for name in ("opd_evolver", "opd_evolver.memory"):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(upstream.joinpath(*name.split(".")))]
        sys.modules[name] = pkg
    path = upstream / "scripts/train/opsd_mem/train_opsd_awm.py"
    spec = importlib.util.spec_from_file_location("longtutor_awm", path)
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)

    # AWM also searches /root's private HF cache. Use the verified explicit local
    # checkpoint on GPUHub, where the job runs under the user's own account.
    def resolve_explicit_model(name):
        local = Path(name).resolve(strict=True)
        if local != a.model.resolve() or not (local / "config.json").is_file():
            raise ValueError("Unexpected model path")
        return str(local)

    runner.resolve_model_name_or_path = resolve_explicit_model
    import torch
    from peft import get_peft_model_state_dict
    from transformers import TrainerCallback, set_seed

    def digest(model):
        sha = hashlib.sha256()
        for key, val in sorted(get_peft_model_state_dict(model).items()):
            sha.update(key.encode())
            sha.update(
                val.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            )
        return sha.hexdigest()

    class Receipt(TrainerCallback):
        def on_train_begin(self, args, state, control, model, **kw):
            self.initial = digest(model)
            self.start = {
                k: v.detach().float().cpu().clone()
                for k, v in model.named_parameters()
                if v.requires_grad
            }
            self.versions = {
                k: v._version for k, v in model.named_parameters() if "lora_" not in k
            }
            if any(
                v.requires_grad
                for k, v in model.named_parameters()
                if k in self.versions
            ):
                raise ValueError("Unfrozen base")

        def on_train_end(self, args, state, control, model, **kw):
            fixed = all(
                v._version == self.versions[k]
                for k, v in model.named_parameters()
                if k in self.versions
            )
            final = digest(model)
            delta = (
                sum(
                    (v.detach().float().cpu() - self.start[k]).square().sum().item()
                    for k, v in model.named_parameters()
                    if k in self.start
                )
                ** 0.5
            )
            receipt = {
                "initial": self.initial,
                "final": final,
                "frozen_versions_unchanged": fixed,
                "weight_delta_l2": delta,
                "steps": state.global_step,
                "log": state.log_history,
                "eligible": result["accepted"] and not a.engineering_smoke,
                "engineering_smoke": a.engineering_smoke,
                "arm": a.arm,
            }
            (a.out / "receipt.json").write_text(json.dumps(receipt, indent=2))
            if not fixed or final == self.initial or not state.global_step:
                raise ValueError("Weight audit failed")

    base = runner.AWMOPSDTrainer

    class AuditedExecutor(base):
        def __init__(self, **kwargs):
            init = kwargs["args"].model_init_kwargs
            init["dtype"] = init.pop("torch_dtype", torch.bfloat16)
            init["device_map"] = {"": 0}
            super().__init__(**kwargs)

        def train(self, *args, **kwargs):
            self.add_callback(Receipt())
            collator = self.data_collator
            panel = json.loads(
                (a.data.parent / "manifest.json").read_text(encoding="utf-8")
            )["pools"]["update"][: a.count]
            if list(self.train_dataset["task_id"]) != [r["id"] for r in panel]:
                raise ValueError("Wrong update panel")
            rows = []
            for feat in self.train_dataset:
                batch = collator([feat])
                sp, tp = [
                    batch[s + "_prompts"][0].tolist() for s in ("student", "teacher")
                ]
                student, teacher = [
                    self.processing_class.decode(ids) for ids in (sp, tp)
                ]
                if (
                    feat["problem"] not in student
                    or feat["problem"] not in teacher
                    or max(len(sp), len(tp)) + 48 > window
                    or "=== Reference Solution ===" in student
                    or "=== Expert Memory ===" in student
                    or feat["solution"] not in teacher
                    or "=== End Reference Solution ===" not in teacher
                    or (skill in teacher) != (a.arm == "both")
                    or skill in student
                    or ("=== End Expert Memory ===" in teacher) != (a.arm == "both")
                ):
                    raise ValueError("Wrong privilege or missing treatment")
                rows.append(
                    {"id": feat["task_id"], "student_ids": sp, "teacher_ids": tp}
                )
            (a.out / "inputs.json").write_text(json.dumps(rows))
            trained = super().train(*args, **kwargs)
            self._save_generation_outputs(self.state.global_step)
            return trained

    runner.AWMOPSDTrainer = AuditedExecutor
    sys.argv = [
        str(path),
        "--model_name_or_path",
        str(a.model),
        "--dataset_path",
        str(a.data),
        "--teacher_mode",
        a.arm,
        "--output_dir",
        str(a.out / "adapter"),
        "--use_peft",
        "true",
        "--fixed_teacher",
        "true",
        "--use_vllm",
        "false",
        "--attn_implementation",
        "sdpa",
        "--bf16",
        "true",
        "--dtype",
        "bfloat16",
        "--num_train_epochs",
        "1",
        "--learning_rate",
        "1e-5",
        "--per_device_train_batch_size",
        "1",
        "--gradient_accumulation_steps",
        "2",
        "--lora_r",
        "8",
        "--lora_alpha",
        "16",
        "--lora_dropout",
        "0",
        "--lora_target_modules",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "--max_length",
        str(window - 48),
        "--max_completion_length",
        "48",
        "--beta",
        "0.5",
        "--lmbda",
        "1",
        "--temperature",
        "1",
        "--jsd_token_clip",
        "0.05",
        "--gradient_checkpointing",
        "true",
        "--report_to",
        "none",
        "--logging_steps",
        "1",
        "--save_strategy",
        "no",
        "--seed",
        "42",
        "--max_train_samples",
        str(a.count),
    ]
    if a.arm == "both":
        sys.argv.extend(
            [
                "--memory_store_dir",
                str(memory),
                "--memory_retrieve_k",
                "0",
                "--memory_top_k",
                "1",
                "--memory_min_score",
                "0" if result["accepted"] else "-2",
            ]
        )
    (a.out / "command.json").write_text(json.dumps(sys.argv, indent=2))
    set_seed(42)
    runner.main()


if __name__ == "__main__":
    main()
