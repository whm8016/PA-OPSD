"""Fit a fresh Qwen adapter using only the official JSON diagnosis value."""

import argparse
import json
import math
import os
import random
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from scripts import train_pa_opsd_sft as sft
from scripts.experiments.diagnosis_probe import official_labels as data
from scripts.experiments.longtutor_reeval import run as archive
from scripts.run_pa_opsd_gold import verify_base

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SEED = 42
LR = 1e-4
ACCUM = 4
FROZEN_INPUTS = {
    "train.jsonl": "b662969b161a742b2e99d3a0404c9e1f59d5fdfe54ba64e8d14d64abe68dfabf",
    "audit.jsonl": "4bce721f5dfe443b513b756a99062b02ad9d08583a139810ece3b7963e948514",
}


def load_inputs(folder):
    manifest = archive.read_json(folder / "manifest.json")
    if (
        manifest["upstream"] != data.PIN
        or manifest["base_pin"] != data.BASE_PIN
        or manifest["cohort"] != data.COHORT
    ):
        raise ValueError("Unexpected protocol")
    if manifest["files"] != FROZEN_INPUTS or manifest["source_predictions"] != data.PREDICTIONS:
        raise ValueError("Prepared tokens or memory sources differ from the audited cohort")
    rows = list(archive.rows(data.checked(folder / "train.jsonl", manifest["files"]["train.jsonl"])))
    audit = list(archive.rows(data.checked(folder / "audit.jsonl", manifest["files"]["audit.jsonl"])))
    if data.cohort_hash(r["sample_id"] for r in rows) != data.COHORT:
        raise ValueError("Changed training IDs or order")
    for row, record in zip(rows, audit, strict=True):
        ids, start = row["input_ids"], row["label_start"]
        if (
            row["sample_id"] != record["sample_id"]
            or row["gold"] != record["gold"]
            or not 0 < row["prompt_tokens"] < start < len(ids) <= data.LIMIT
            or len(ids) != record["sequence_tokens"]
            or record["label_ids"] != ids[start:]
        ):
            raise ValueError(f"Inconsistent diagnosis mask: {row['sample_id']}")
    return rows


def smoke_rows(rows):
    return [
        max((row for row in rows if row["gold"] == label), key=lambda r: len(r["input_ids"]))
        for label in archive.LABELS
    ]


def label_loss(model, row, device, offload):
    import torch

    ids = torch.tensor([row["input_ids"]], device=device)
    labels = ids.clone()
    labels[:, : row["label_start"]] = -100
    loss, _ = sft.assistant_token_loss(
        model,
        {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)},
        offload_saved_tensors=offload,
    )
    return loss


def update_norms(model):
    """Frobenius norm of scale * B @ A via rank-sized Gram matrices. Base stays frozen."""
    layers = {}
    for name, module in model.named_modules():
        if not hasattr(module, "lora_A") or "default" not in module.lora_A:
            continue
        a = module.lora_A["default"].weight.detach().cpu().double()
        b = module.lora_B["default"].weight.detach().cpu().double()
        squared = ((b.T @ b) * (a @ a.T)).sum().item() * module.scaling["default"] ** 2
        if not math.isfinite(squared) or squared < 0:
            raise ValueError(f"Invalid effective weight change: {name}")
        size = a.shape[1] * b.shape[0]
        layers[name] = {
            "frobenius": math.sqrt(squared),
            "weight_elements": size,
            "rms": math.sqrt(squared / size),
        }
    if not layers:
        raise ValueError("No LoRA layers")
    return layers


def balanced_weights(rows):
    counts = Counter(row["gold"] for row in rows)
    if set(counts) != set(archive.LABELS):
        raise ValueError("Expected all four diagnosis classes in the training cohort")
    return {label: len(rows) / (len(counts) * n) for label, n in counts.items()}


def fit(model, rows, device, out, *, offload, weights=None):
    import torch

    if not rows or len(rows) % ACCUM:
        raise ValueError("Expected complete accumulation groups")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    order = list(rows)
    random.Random(SEED).shuffle(order)
    model.train()
    opt.zero_grad(set_to_none=True)
    with (out / "steps.jsonl").open("x", encoding="utf-8") as log:
        for offset in range(0, len(order), ACCUM):
            batch = order[offset : offset + ACCUM]
            losses = []
            weighted_losses = []
            for row in batch:
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    loss = label_loss(model, row, device, offload)
                if not torch.isfinite(loss).item():
                    raise ValueError(f"Nonfinite loss: {row['sample_id']}")
                objective = loss if weights is None else loss * weights[row["gold"]]
                (objective / ACCUM).backward()
                weighted_losses.append(objective.item())
                losses.append(loss.item())
            norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            print(
                json.dumps(
                    {
                        "step": offset // ACCUM + 1,
                        "mean_loss": sum(losses) / ACCUM,
                        "mean_objective": sum(weighted_losses) / ACCUM,
                        "grad_norm_before_clip": norm,
                        "losses": losses,
                        "ids": [row["sample_id"] for row in batch],
                    }
                ),
                file=log,
                flush=True,
            )


def check_base_directory(model_dir):
    for name in (
        "adapter_config.json",
        "model.safetensors",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "chat_template.jinja",
        "chat_template.json",
        "chat_templates",
    ):
        if (model_dir / name).exists():
            raise ValueError(f"Unexpected override in the pinned base directory: {name}")


def configure_training_allocator(env):
    # Varying 24k–28k token histories fragmented the 24 GB card after the smoke test.
    # PyTorch 2.7 on the training instance reads the legacy CUDA variable.
    env.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        env.get("PYTORCH_ALLOC_CONF", "expandable_segments:True,garbage_collection_threshold:0.8"),
    )
    return {k: env[k] for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF") if k in env}


def new_student(model_dir):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, set_seed

    set_seed(SEED)
    dtype = torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
    )
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    base.get_input_embeddings().to(dtype=dtype)
    base.get_output_embeddings().to(dtype=dtype)
    base.config.use_cache = False
    model = get_peft_model(
        base,
        LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05, target_modules=list(TARGETS)),
    )
    if any(p.requires_grad and ".lora_" not in n for n, p in model.named_parameters()):
        raise ValueError("Unexpected trainable base parameter")
    return model


def train(inputs, model_dir, pin, out, smoke, class_weighting="none"):
    allocator_env = configure_training_allocator(os.environ)
    import torch

    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This training configuration needs a BF16-capable CUDA device")
    rows = load_inputs(inputs)
    if class_weighting not in ("none", "balanced"):
        raise ValueError("Unknown class weighting")
    weights = balanced_weights(rows) if class_weighting == "balanced" else None
    class_counts = Counter(row["gold"] for row in rows)
    if smoke:
        rows = smoke_rows(rows)
    data.checked(pin, data.BASE_PIN)
    check_base_directory(model_dir)
    verify_base(model_dir, pin)
    data.checked(model_dir / "model.safetensors.index.json", archive.WEIGHT_INDEX_SHA256)
    out.mkdir(parents=True, exist_ok=False)
    config = {
        "seed": SEED,
        "learning_rate": LR,
        "accumulation": ACCUM,
        "optimizer": "AdamW",
        "weight_decay": 0,
        "max_grad_norm": 1,
        "epochs": 1,
        "rank": 8,
        "alpha": 16,
        "dropout": 0.05,
        "targets": TARGETS,
        "smoke": smoke,
        "dtype": "bf16",
        "quantization": "nf4-double",
        "attention": "sdpa",
        "allocator_env": allocator_env,
        "class_weighting": class_weighting,
        "class_counts_full_train": class_counts,
        "class_weights": weights,
        "label_reduction": "mean per example",
        "initialization": "fresh zero-effective LoRA on pinned base",
        "objective": "causal CE on English diagnosis only",
        "inputs": archive.digest(inputs / "manifest.json"),
        "base_pin": data.BASE_PIN,
        "upstream": data.PIN,
        "software": {p: version(p) for p in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
        "gpu": torch.cuda.get_device_name(device),
        "training_code": archive.digest(Path(__file__)),
        "loss_code": archive.digest(Path(sft.__file__)),
        "rows": len(rows),
        "expected_steps": len(rows) // ACCUM,
    }
    archive.write_json(out / "config.json", config)
    model = new_student(model_dir)
    initial = update_norms(model)
    if any(v["frobenius"] != 0 for v in initial.values()) or any(
        sum(n.endswith("." + t) for n in initial) != model.config.num_hidden_layers for t in TARGETS
    ):
        raise ValueError("Expected zero initial update and seven adapted projections per transformer block")
    torch.cuda.reset_peak_memory_stats()
    fit(model, rows, device, out, offload=True, weights=weights)
    final = update_norms(model)
    if any(v["frobenius"] <= 0 for v in final.values()):
        raise RuntimeError("One or more targeted LoRA layers never changed")
    archive.write_json(out / "weight_changes.json", final)
    model.save_pretrained(out / "adapter")
    files = [
        "config.json",
        "steps.jsonl",
        "weight_changes.json",
        "adapter/adapter_config.json",
        "adapter/adapter_model.safetensors",
    ]
    archive.write_json(
        out / "receipt.json",
        {
            "config": config,
            "initial_delta_frobenius": 0,
            "final_delta_frobenius": math.sqrt(sum(v["frobenius"] ** 2 for v in final.values())),
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
            "files": {n: archive.digest(out / n) for n in files},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "model-dir", "pin", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--class-weighting", choices=("none", "balanced"), default="none")
    parser.add_argument("--smoke", action="store_true")
    train(**vars(parser.parse_args()))
