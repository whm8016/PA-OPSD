"""Train Qwen on four diagnosis choices with optional out-of-fold teacher targets."""
import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)

from scripts.experiments.diagnosis_probe.run import (
    LABELS,
    digest,
    read_json,
    read_rows,
    write_json,
)
from scripts.run_pa_opsd_gold import check_update, verify_base


def train(inputs, model, pin, out, arm, smoke):
    set_seed(42)
    manifest = read_json(inputs / "manifest.json")
    if list(LABELS) != manifest["labels"] or any(
        digest(inputs / n) != h for n, h in manifest["files"].items()
    ):
        raise ValueError("Changed training bundle")
    verify_base(model, pin)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    choices = [tok.encode(c, add_special_tokens=False) for c in "ABCD"]
    if any(len(c) != 1 for c in choices) or len({c[0] for c in choices}) != 4:
        raise ValueError("Expected distinct single-token answers")
    letters = [c[0] for c in choices]

    def encode(rows):
        for row in rows:
            row["ids"] = tok.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
            if len(row["ids"]) > 32768:
                raise ValueError("Full prompt exceeds context")
        return rows

    rows = encode(read_rows(inputs / "train.jsonl"))
    dev = encode(read_rows(inputs / "dev.jsonl"))
    if len(rows) != 420 or len(dev) != 140:
        raise ValueError("Unexpected cohort")
    if smoke:
        rows = sorted(rows, key=lambda r: len(r["ids"]), reverse=True)[:4]
        dev = dev[:2]
    random.Random(42).shuffle(rows)
    out.mkdir(parents=True, exist_ok=False)
    config = {"arm": arm, "smoke": smoke, "seed": 42, "lr": 2e-5, "rank": 8, "accumulation": 4,
                  "max_length": max(len(r["ids"]) for r in rows), "labels": LABELS, "letters": letters,
                  "pin": digest(pin), "inputs": digest(inputs / "manifest.json"), "runner": digest(Path(__file__)),
                  "teacher_weight": 0.5 if arm == "distill" else 0.0}
    write_json(out / "config.json", config)
    dtype = torch.bfloat16
    net = AutoModelForCausalLM.from_pretrained(
        model, local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa", device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
    net = prepare_model_for_kbit_training(net, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant": False})
    net.get_input_embeddings().to(dtype=dtype)
    net.get_output_embeddings().to(dtype=dtype)
    net = get_peft_model(net, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                         lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    # The feed-forward network operates independently on each token. Checkpoint
    # short blocks so a long student's history fits during backward on a 4090.
    from torch.utils.checkpoint import checkpoint

    def chunked(original):
        def forward(hidden):
            if hidden.size(1) <= 8192 or not torch.is_grad_enabled():
                return original(hidden)
            return torch.cat([checkpoint(original, block, use_reentrant=False)
                              for block in hidden.split(2048, dim=1)], dim=1)
        return forward

    for layer in net.get_base_model().model.layers:
        layer.mlp.forward = chunked(layer.mlp.forward)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=0.0)

    def scores(row):
        ids = torch.tensor([row["ids"]], device="cuda")
        with torch.autocast(device_type="cuda", dtype=dtype):
            logits = net(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        return logits[0, -1, letters].float()

    net.train()
    total = 0.0
    for i, row in enumerate(rows, 1):
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            logp = scores(row).log_softmax(dim=-1)
            loss = -logp[LABELS.index(row["gold"])]
            if arm == "distill":
                soft = torch.tensor(row["teacher"], device=logp.device)
                loss = (loss - (soft * logp).sum()) / 2
        (loss / 4).backward()
        total += loss.item()
        if i % 4 == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad()
            print(f"step={i // 4}/{len(rows) // 4} mean_loss={total / i:.5f}", flush=True)
    net.save_pretrained(out)
    write_json(out / "training_summary.json", {"metrics": {"train_loss": total / len(rows)},
               "steps": len(rows) // 4})
    check_update(out)
    net.eval()
    with torch.inference_mode(), (out / "predictions.jsonl").open("x", encoding="utf-8") as file:
        for row in dev:
            p = scores(row).softmax(dim=-1)
            if not torch.isfinite(p).all().item():
                raise ValueError(f"Non-finite diagnosis probabilities for {row['sample_id']}")
            print(json.dumps({"sample_id": row["sample_id"], "probabilities": p.tolist(),
                              "prediction": LABELS[p.argmax().item()]}, allow_nan=False), file=file, flush=True)
    write_json(out / "receipt.json", {**config, "steps": len(rows) // 4, "predictions": len(dev),
               "sha256": {n: digest(out / n) for n in
               ("adapter_model.safetensors", "adapter_config.json", "predictions.jsonl")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "model", "pin", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("arm", choices=["gold", "distill"])
    parser.add_argument("--smoke", action="store_true")
    train(**vars(parser.parse_args()))
