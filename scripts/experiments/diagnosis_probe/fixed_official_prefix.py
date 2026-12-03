"""Compare the base and diagnosis adapter on identical official diagnosis prefixes."""

import argparse
import hashlib
import json
import os
from functools import partial
from importlib.metadata import version
from pathlib import Path

from scripts.experiments.diagnosis_probe import eval_official_labels as evaluation
from scripts.experiments.diagnosis_probe import official_labels as data
from scripts.experiments.diagnosis_probe import run as probe
from scripts.experiments.diagnosis_probe.train_official_labels import (
    check_base_directory,
)
from scripts.run_pa_opsd_gold import verify_base

archive = evaluation.archive


def cases(bundle, tokenizer_dir):
    from transformers import AutoTokenizer

    manifest = evaluation.dev_inputs(bundle)
    upstream = archive.load_upstream(bundle)
    pin = archive.read_json(bundle / "base_model.json")
    check_base_directory(tokenizer_dir)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        data.checked(tokenizer_dir / name, pin["config_and_tokenizer_sha256"][name])
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    ids = manifest["ids"]
    inputs = archive.prediction_rows(bundle / "inputs.jsonl", ids)
    gold = archive.prediction_rows(bundle / "gold.jsonl", ids)
    base = archive.prediction_rows(bundle / "base.jsonl", ids)
    for key in ids:
        queries = {"memory": [{"query": r["query"]} for r in gold[key]["memory"]]}
        system, user = upstream._build_prompts(inputs[key], queries)
        prompt_hash = hashlib.sha256(
            json.dumps([system, user], ensure_ascii=False).encode()
        ).hexdigest()
        if (
            prompt_hash != manifest["prompt_sha256"][key]
            or upstream._sample_key(inputs[key]) != key
        ):
            raise ValueError(f"Public prompt changed: {key}")
        messages = upstream.build_messages(system, user)
        memory, blank = data.memory_prefix(base[key])
        candidates = {}
        prefix = None
        for label in archive.LABELS:
            row = data.encode(tokenizer, messages, memory, label)
            start = row["label_start"]
            candidate_prefix = row["input_ids"][:start]
            if prefix is not None and candidate_prefix != prefix:
                raise ValueError(
                    f"Candidate tokenization changed the fixed prefix: {key}"
                )
            prefix = candidate_prefix
            candidates[label] = row["input_ids"][start:]
        yield key, prefix, candidates, blank


def chunked_mlp_forward(forward, chunk_size, hidden_states):
    """Qwen2's feed-forward layer acts independently on each sequence position."""
    import torch

    if hidden_states.shape[1] <= chunk_size:
        return forward(hidden_states)
    return torch.cat([forward(chunk) for chunk in hidden_states.split(chunk_size, dim=1)], dim=1)


def score(bundle, model_dir, train_run, out, mlp_chunk_tokens=0):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected a BF16-capable CUDA device")
    receipt_file = train_run / "receipt.json"
    receipt = archive.read_json(receipt_file)
    config = receipt["config"]
    if (
        config["base_pin"] != data.BASE_PIN
        or config["smoke"]
        or config["rows"] != 420
        or config["expected_steps"] != 105
    ):
        raise ValueError("Expected the completed full diagnosis training run")
    for name, digest in receipt["files"].items():
        data.checked(train_run / name, digest)
    examples = list(cases(bundle, model_dir))
    pin_path = bundle / "base_model.json"
    verify_base(model_dir, pin_path)
    pin = archive.read_json(pin_path)
    data.checked(model_dir / "model.safetensors.index.json", pin["weight_index_sha256"])
    base = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(
        base, train_run / "adapter", is_trainable=False
    ).eval()
    backbone = model.get_base_model()
    if mlp_chunk_tokens:
        if mlp_chunk_tokens < 1 or backbone.config.model_type != "qwen2":
            raise ValueError("MLP chunking requires Qwen2 and a positive chunk size")
        for layer in backbone.model.layers:
            layer.mlp.forward = partial(chunked_mlp_forward, layer.mlp.forward, mlp_chunk_tokens)
    out.mkdir(parents=True, exist_ok=False)
    archive.write_json(
        out / "settings.json",
        {
            "bundle": evaluation.BUNDLE,
            "training_receipt": archive.digest(receipt_file),
            "adapter": receipt["files"]["adapter/adapter_model.safetensors"],
            "code": archive.digest(Path(__file__)),
            "candidate_code": archive.digest(Path(probe.__file__)),
            "prefix_source": archive.digest(bundle / "base.jsonl"),
            "score": "sum of token log probabilities for complete diagnosis value",
            "dtype": "bfloat16",
            "mlp_chunk_tokens": mlp_chunk_tokens,
            "software": {
                name: version(name) for name in ("torch", "transformers", "peft")
            },
        },
    )
    with (
        torch.inference_mode(),
        (out / "fixed_prefix.jsonl").open("x", encoding="utf-8") as log,
    ):
        for key, prefix, candidates, blank in examples:
            with model.disable_adapter():
                original, _ = probe.score_tokens(
                    backbone, prefix, candidates, backbone.device, False
                )
            trained, _ = probe.score_tokens(
                backbone, prefix, candidates, backbone.device, False
            )
            print(
                json.dumps(
                    {
                        "_key": key,
                        "prefix_tokens": len(prefix),
                        "blank_prefix": blank,
                        "base_scores": original,
                        "trained_scores": trained,
                        "base": max(original, key=original.get),
                        "trained": max(trained, key=trained.get),
                    },
                    allow_nan=False,
                ),
                file=log,
                flush=True,
            )
    archive.prediction_rows(out / "fixed_prefix.jsonl", [case[0] for case in examples])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--train-run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mlp-chunk-tokens", type=int, default=0)
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0 for the official prompt")
    bundle, model_dir = args.bundle.resolve(), args.model_dir.resolve()
    if args.train_run and args.out:
        score(bundle, model_dir, args.train_run.resolve(), args.out, args.mlp_chunk_tokens)
    elif not args.train_run and not args.out:
        checks = list(cases(bundle, model_dir))
        print(
            json.dumps(
                {
                    "cases": len(checks),
                    "blank_prefixes": sum(r[3] for r in checks),
                    "max_prefix_tokens": max(len(r[1]) for r in checks),
                }
            )
        )
    else:
        parser.error("Pass --train-run and --out together for GPU scoring")
