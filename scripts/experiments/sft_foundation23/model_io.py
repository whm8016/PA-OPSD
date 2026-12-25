"""The same NF4 base, adapter and greedy decoding path as the SFT trials."""
import hashlib
import json
import os
from pathlib import Path

BASE_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
PIN = "019c6ba25a77cd8ef587990201815cea31ac1fb3b9a373b13068d0a76ef164d7"

def validate_base(folder):
    from scripts.experiments.action_distillation.provenance import verified_base
    pin = Path(__file__).with_name("base_verification.json")
    manifest = json.loads(pin.read_bytes())
    if hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() != PIN:
        raise ValueError("Base manifest changed")
    return verified_base(pin.parent, Path(folder))["base_revision"]

def writer(base, adapter, info):
    """Only accept a local, verified Qwen2.5-7B baseline. Load no teacher."""
    if info["base"] != BASE_REVISION or validate_base(base) != BASE_REVISION:
        raise ValueError("Unexpected base model")
    adapter = Path(adapter)
    weight = adapter / "adapter_model.safetensors"
    if hashlib.sha256(weight.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Adapter changed")
    deterministic = info.get("deterministic", False)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from transformers import AutoTokenizer
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    from scripts.experiments.study_cards import content_opsd as op
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 CUDA required")
    if deterministic:
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = op.baseline.new_student(base)
    reduce_mlp_peak(model, training_only=False)
    cfg = model.peft_config["default"]
    signed = json.loads((adapter / "adapter_config.json").read_bytes())
    if (model.active_adapter != "default" or signed["r"] != cfg.r or
            signed["lora_alpha"] != cfg.lora_alpha or set(signed["target_modules"]) != set(cfg.target_modules)):
        raise ValueError("Unexpected LoRA configuration")
    saved = load_file(str(weight))
    set_peft_model_state_dict(model, saved, adapter_name="default")
    count = 0
    for name, param in model.named_parameters():
        if "lora_" in name:
            if not torch.equal(param.detach().cpu(), saved.pop(name.replace(".default.", "."))):
                raise ValueError("PEFT load mismatch")
            count += param.numel()
    if saved or count != 20185088:
        raise ValueError("Missing or unexpected LoRA tensors")
    model.requires_grad_(False).eval()
    if tok.eos_token_id != 151645 or set(model.generation_config.eos_token_id) != {151645, 151643}:
        raise ValueError("Unexpected EOS profile")

    @torch.inference_mode()
    def answer(public, *, limit):
        p = op.ids(tok, public)
        if not isinstance(limit, int) or limit < 1 or len(p) + limit > 32768:
            raise ValueError("Invalid response budget")
        x = torch.tensor([p], device="cuda", dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=limit,
                               do_sample=False, pad_token_id=tok.eos_token_id, use_cache=True)
        if not torch.equal(y[:, :len(p)], x):
            raise RuntimeError("Prompt changed")
        ids = y[0, len(p):].tolist()
        return dict(limit=limit, ids=ids, prompt_tokens=len(p), content=tok.decode(ids, skip_special_tokens=True))

    answer.protocol = info["protocol"]
    return answer
