"""Run a read-only full-vocabulary CPU BF16 intervention on paired public prompts."""

import json
import os
import resource
import sys
import time
from pathlib import Path

import peft
import torch
from provenance import digest, verified_base
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(f):
    return json.loads(Path(f).read_text("utf8"))


def save(f, v):
    with Path(f).open("x") as s:
        json.dump(v, s, ensure_ascii=False, allow_nan=False, indent=2)


def log(*a):
    print(time.strftime("%FT%T"), *a, flush=True)


def check(model, expected):
    assert not model.training and all(
        not x.requires_grad and x.grad is None and x.device.type == "cpu"
        for x in model.parameters()
    )
    got = peft.get_peft_model_state_dict(model, adapter_name="default")
    assert len(got) == len(expected) == 392 and got.keys() == expected.keys()
    assert all(torch.equal(v, expected[k].to(v.dtype)) for k, v in got.items())


def readout(model, r, digits, probe=False):
    n = len(r["high"]) + 1
    tokens = torch.tensor(r["ids"], dtype=torch.long)
    assert tokens.shape[0] == 2 and (tokens[0] != tokens[1]).sum().item() == 1
    assert tokens[:, r["diff"]].tolist() == [digits[r["a"]], digits[r["b"]]]
    assert tokens[0, -n + 1 :].tolist() == [digits[int(v)] for v in r["high"]]
    logits = model(input_ids=tokens, use_cache=False, logits_to_keep=n).logits.float()
    assert logits.shape[:2] == (2, n) and torch.isfinite(logits).all()
    values = logits.log_softmax(-1)
    if probe:
        # No number suffix is visible while predicting the first prefix digit.
        ref = model(
            input_ids=tokens[:, : -n + 1], use_cache=False, logits_to_keep=1
        ).logits.float()
        diff = (ref[:, 0, digits] - logits[:, 0, digits]).abs().max().item()
        assert (
            diff < 0.6
            and ref[:, 0].argmax(-1).tolist() == logits[:, 0].argmax(-1).tolist()
        ), diff
    return {
        "id": r["id"],
        "qid": r["qid"],
        "a": r["a"],
        "b": r["b"],
        "high": r["high"],
        "diff": r["diff"],
        "tokens": tokens.shape[1],
        "greedy": logits.argmax(-1).tolist(),
        "digit_logp": values[:, :, digits].tolist(),
    }


def main(mode):
    assert (
        __debug__
        and mode in ["probe", "full"]
        and os.environ["CUDA_VISIBLE_DEVICES"] == ""
        and not torch.cuda.is_available()
    )
    assert torch.get_num_threads() == 6
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    out = Path(mode)
    out.mkdir()
    probe = mode == "probe"
    cfg = load("config.json")
    src = Path("inputs.jsonl")
    assert digest(src) == cfg["inputs"]
    base = Path.home() / "opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
    log("verifying", torch.__version__, torch.get_num_threads())
    pin = verified_base(Path.cwd(), base)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    assert tok.encode("0123456789", add_special_tokens=False) == cfg["digits"]
    paths = {}
    for k, v in cfg["arms"].items():
        p = Path("..") / v["folder"]
        assert (
            digest(p / "adapter_config.json") == v["config"]
            and digest(p / "adapter_model.safetensors") == v["adapter"]
        )
        paths[k] = p
    binding = {
        "config": cfg,
        "code": digest(Path(__file__)),
        "base": pin["base_revision"],
        "updates": 0,
        "dtype": "bf16",
        "threads": 6,
        "cuda": False,
    }
    if not probe:
        assert load("probe/ok.json")["binding"] == binding
    save(out / "config.json", binding)
    data = [json.loads(l) for l in src.read_text().splitlines()]
    assert len(data) == cfg["n"] == 140
    data = data[:4] if probe else data
    log("loading bf16")
    backbone = AutoModelForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model = peft.PeftModel.from_pretrained(
        backbone,
        str(next(iter(paths.values()))),
        is_trainable=False,
        autocast_adapter_dtype=False,
    )
    model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    for arm, path in paths.items():
        expected = load_file(str(path / "adapter_model.safetensors"), device="cpu")
        peft.set_peft_model_state_dict(model, expected, adapter_name="default")
        model.eval().requires_grad_(False)
        check(model, expected)
        file = out / (arm + ".jsonl")
        start = time.monotonic()
        log("start", arm)
        with file.open("x", encoding="utf8") as f, torch.inference_mode():
            for i, r in enumerate(data, 1):
                row = readout(model, r, cfg["digits"], probe and i == 1)
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                if i <= 4 or i % 10 == 0:
                    log(
                        arm,
                        i,
                        round(time.monotonic() - start, 2),
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    )
        check(model, expected)
        save(
            out / (arm + ".json"),
            {
                "arm": arm,
                "n": len(data),
                "output": digest(file),
                "verified": 392,
                "elapsed": time.monotonic() - start,
                "binding": binding,
            },
        )
    save(
        out / "ok.json",
        {
            "binding": binding,
            "mode": mode,
            "n": len(data) * len(paths),
            "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )
    log("done")


if __name__ == "__main__":
    main(sys.argv[1])
