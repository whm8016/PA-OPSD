"""Start at the assistant boundary, no lexical prefix or logits processor."""

import json
import os
import re
import resource
import sys
import time
from pathlib import Path

import peft
import torch
from provenance import digest, verified_base
from safetensors.torch import load_file
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)


def log(*args):
    print(time.strftime("%FT%T"), *args, flush=True)


def load(path):
    return json.loads(Path(path).read_text("utf8"))


def save(path, x):
    with path.open("x") as f:
        json.dump(x, f, indent=2, allow_nan=False)


def check(model, expected):
    assert not model.training and all(
        v.device.type == "cpu" and not v.requires_grad and v.grad is None
        for v in model.parameters()
    )
    got = peft.get_peft_model_state_dict(model, adapter_name="default")
    assert len(got) == len(expected) == 392 and got.keys() == expected.keys()
    assert all(torch.equal(v, expected[k].to(v.dtype)) for k, v in got.items())


class Closing(StoppingCriteria):
    def __init__(self, tokenizer, width):
        self.tokenizer = tokenizer
        self.width = width
        self.ends = {}

    def __call__(self, input_ids, scores, **kwargs):
        ids = input_ids[:, self.width :]
        texts = self.tokenizer.batch_decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        for i, t in enumerate(texts):
            if i not in self.ends and re.search(r"\[\d+\]", t):
                self.ends[i] = ids.size(1)
        return torch.tensor(
            [i in self.ends for i in range(len(texts))],
            dtype=torch.bool,
            device=input_ids.device,
        )


def generate(model, tok, rows, cfg, eos):
    seq = [v for r in rows for v in r["ids"]]
    width = max(map(len, seq))
    pad = tok.pad_token_id
    inputs = torch.full((len(seq), width), pad, dtype=torch.long)
    mask = torch.zeros_like(inputs)
    for i, v in enumerate(seq):
        inputs[i, -len(v) :] = torch.tensor(v)
        mask[i, -len(v) :] = 1
        assert inputs[i][mask[i].bool()].tolist() == v
    stop = Closing(tok, width)
    with torch.inference_mode():
        outputs = model.generate(
            input_ids=inputs,
            attention_mask=mask,
            do_sample=False,
            num_beams=1,
            pad_token_id=pad,
            eos_token_id=eos,
            use_cache=True,
            max_new_tokens=cfg["limit"],
            stopping_criteria=StoppingCriteriaList([stop]),
        )
    assert torch.equal(outputs[:, :width], inputs)
    records = []
    for i, x in enumerate(outputs[:, width:].tolist()):
        j = next((k + 1 for k, v in enumerate(x) if v in eos), cfg["limit"])
        cut = min(j, stop.ends.get(i, cfg["limit"]))
        assert cut <= len(x) and all(v == pad for v in x[cut:])
        out = x[:cut]
        text = tok.decode(
            out, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        reason = "bracket" if i in stop.ends else "eos" if out[-1] in eos else "limit"
        assert (reason == "bracket") == bool(re.search(r"\[\d+\]", text))
        records.append(
            {
                "prompt_tokens": len(seq[i]),
                "width": width,
                "tokens": out,
                "text": text,
                "reason": reason,
            }
        )
    return [records[k : k + 4] for k in range(0, len(records), 4)]


def run(mode):
    assert __debug__ and mode in ("probe", "full")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_available()
    assert torch.get_num_threads() == 6
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    d = Path(mode)
    d.mkdir()
    cfg = load("config.json")
    assert cfg["inputs"] == digest(Path("inputs.jsonl"))
    base = Path.home() / "opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
    pin = verified_base(Path.cwd(), base)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    path = Path("..") / cfg["arm"]["folder"]
    assert digest(path / "adapter_model.safetensors") == cfg["arm"]["adapter"]
    assert digest(path / "adapter_config.json") == cfg["arm"]["config"]
    log("loading", mode)
    net = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model = peft.PeftModel.from_pretrained(
        net, str(path), is_trainable=False, autocast_adapter_dtype=False
    )
    model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    expected = load_file(str(path / "adapter_model.safetensors"), device="cpu")
    check(model, expected)
    eos = model.generation_config.eos_token_id
    if isinstance(eos, int):
        eos = [eos]
    assert tok.eos_token_id in eos
    binding = {
        "code": digest(Path(__file__)),
        "base": pin["base_revision"],
        "config": cfg,
        "threads": 6,
        "cuda": False,
        "updates": 0,
        "dtype": "bf16",
        "eos": eos,
        "pad": tok.pad_token_id,
        "torch": torch.__version__,
        "greedy": True,
    }
    if mode == "full":
        assert binding == load("probe/ok.json")["binding"]
    save(d / "config.json", binding)
    rows = [json.loads(t) for t in Path("inputs.jsonl").read_text().splitlines()]
    bs = cfg["batch_people"]
    assert len(rows) == 110 and len(rows) % bs == 0
    if mode == "probe":
        rows = rows[:bs]
    start = time.monotonic()
    out = d / "responses.jsonl"
    with out.open("x", encoding="utf8") as f:
        for i in range(0, len(rows), bs):
            results = generate(model, tok, rows[i : i + bs], cfg, eos)
            assert len(results) == bs
            for j, v in enumerate(results):
                print(
                    json.dumps({"index": i + j, "answers": v}, ensure_ascii=False),
                    file=f,
                    flush=True,
                )
            log(
                mode,
                i + bs,
                round(time.monotonic() - start, 2),
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
    check(model, expected)
    save(
        d / "ok.json",
        {
            "binding": binding,
            "rows": len(rows),
            "output": digest(out),
            "verified": 392,
            "time": time.monotonic() - start,
        },
    )
    log("done", mode)


if __name__ == "__main__":
    run(sys.argv[1])
