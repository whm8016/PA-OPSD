"""Use local HF generation as transport for the unmodified LongTutor evaluator."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from threading import Lock


def main(argv=None, *, loaded_model=None, loaded_tokenizer=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "model", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=False)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str((a.bundle / "upstream").resolve()))
    import eval_ai_tutor as official

    hash_file = a.bundle / "prompt_hashes.json"
    if hash_file.is_file():
        expected_hashes = json.loads(hash_file.read_bytes())
        query_rows = {
            v["_key"]: v
            for v in map(
                json.loads, (a.bundle / "queries.jsonl").read_bytes().splitlines()
            )
        }
        actual = {}
        for sample in map(
            json.loads, (a.bundle / "inputs.jsonl").read_bytes().splitlines()
        ):
            key = official._sample_key(sample)
            pair = official._build_prompts(sample, query_rows[key])
            actual[key] = hashlib.sha256(
                json.dumps(pair, ensure_ascii=False).encode()
            ).hexdigest()
        if actual != expected_hashes:
            raise ValueError(
                "Official prompt hash mismatch; launch with PYTHONHASHSEED=0"
            )
    if (loaded_model is None) != (loaded_tokenizer is None):
        raise ValueError("Provide both a loaded policy and tokenizer")
    if loaded_model is not None:
        if a.adapter:
            raise ValueError("Do not reapply an adapter to a loaded policy")
        model, tok = loaded_model, loaded_tokenizer
    else:
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(
            a.model,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda"},
        )
        if a.adapter:
            model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    lock = Lock()

    def transport(messages, model, temperature, max_completion_tokens, debug):
        with lock, torch.inference_mode():
            text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(
                policy.get_input_embeddings().weight.device
            )
            if ids.shape[1] + max_completion_tokens > 32768:
                raise ValueError("Prompt plus generation exceeds model context")
            generated = policy.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                max_new_tokens=max_completion_tokens,
            )
            response = tok.decode(
                generated[0, ids.shape[1] :], skip_special_tokens=True
            )
            with (a.out / "raw.jsonl").open("a", encoding="utf-8") as f:
                print(
                    json.dumps(
                        {
                            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                            "prompt_tokens": ids.shape[1],
                            "text": response,
                        },
                        ensure_ascii=False,
                    ),
                    file=f,
                )
            return response

    policy = model
    failures = []

    def checked_transport(**kwargs):
        try:
            return transport(**kwargs)
        except Exception as exc:
            with lock:
                failures.append({"error": repr(exc), "type": type(exc).__name__})
                (a.out / "transport_errors.json").write_text(
                    json.dumps(failures, indent=2)
                )
            raise

    prior_transport = official.chat_completion_with_retry
    official.chat_completion_with_retry = checked_transport
    try:
        rc = official.main(
            [
                "--input",
                str(a.bundle / "inputs.jsonl"),
                "--tests",
                str(a.bundle / "queries.jsonl"),
                "--model",
                "local_executor",
                "--output",
                str(a.out / "predictions.jsonl"),
                "--temperature",
                "0",
                "--max_tokens",
                "3000",
                "--workers",
                "2",
            ]
        )
    finally:
        official.chat_completion_with_retry = prior_transport
    predictions = (a.out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    expected = (a.bundle / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    if failures or sorted(json.loads(l)["_key"] for l in predictions) != sorted(
        json.loads(l)["_key"] for l in expected
    ):
        raise RuntimeError(
            "Incomplete evaluation or inference transport failure; preserve this attempt"
        )
    if rc:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
