"""GPU entry. Frozen public-message inference, no grader, optimizer or training labels."""

import sys
from pathlib import Path

import bitsandbytes
import peft
import torch
import transformers

from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
from scripts.experiments.study_cards.plan_a.train import append, data, generate, op
from scripts.experiments.study_cards.plan_a.warm import weights


@torch.inference_mode()
def decode(model, tok, rows, output, prior, mode):
    for i in range(0, len(rows), 4):
        batch = rows[i : i + 4]
        prompts = [op.ids(tok, r["public"]) for r in batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seqs = generate(model, prompts, tok)
        for r, p, s in zip(batch, prompts, seqs, strict=True):
            row = {k: r[k] for k in ("arm", "id", "i", "prediction")}
            row.update(
                prompt=p, tokens=s, content=tok.decode(s, skip_special_tokens=True)
            )
            assert 0 < len(s) <= 192
            append(output / "responses.jsonl", row)
            if mode == "probe":
                assert row["content"].strip()
                assert all(row[k] == v for k, v in prior[r["i"]].items()), (
                    "A replay mismatch"
                )
        print(mode, i + len(batch), len(rows), flush=True)


def run(mode):
    assert __debug__ and mode in ("probe", "formal", "reverse")
    out = Path(mode)
    out.mkdir()
    cfg = data.read_json(Path("config.json"))
    base = Path.home() / "opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
    prior = Path("../grounded_opd_bupt_20261215_r1/uniform")
    lora = prior / "adapter"
    cache = prior / "generate/responses.jsonl"
    assert cfg["adapter"] == data.digest(lora / "adapter_model.safetensors")
    assert cfg["cache"] == data.digest(cache) and cfg["panel"] == data.digest(
        Path("panel.jsonl")
    )
    version = op.verified_base(Path("pin"), base)["base_revision"]
    tok = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True)
    panel = data.read_jsonl(Path("panel.jsonl"))
    old = data.read_jsonl(cache)
    assert len(panel) == 700 and len(old) == 140
    for i, r in enumerate(old):
        a = panel[5 * i]
        assert (
            a["arm"] == "A"
            and a["id"] == r["id"] == cfg["ids"][i]
            and a["prediction"] == r["prediction"]
        )
        assert op.ids(tok, a["public"]) == r["prompt"]
        assert tok.decode(r["tokens"], skip_special_tokens=True) == r["content"]
    binding = {
        "base": version,
        "adapter": cfg["adapter"],
        "cache": cfg["cache"],
        "panel": cfg["panel"],
        "code": data.digest(Path(__file__)),
        "versions": [
            torch.__version__,
            transformers.__version__,
            peft.__version__,
            bitsandbytes.__version__,
        ],
        "gpu": torch.cuda.get_device_name(),
        "batch": 4,
        "limit": 192,
        "greedy": True,
        "updates": 0,
    }
    if mode == "probe":
        rows = panel[::5][:4]
    else:
        assert data.read_json(Path("probe/ok.json"))["binding"] == binding
        rows = [
            r
            for k in ("BCD" if mode == "formal" else "R")
            for r in panel
            if r["arm"] == r["source"] == k
        ]
    data.write_json(
        out / "config.json",
        {"binding": binding, "mode": mode, "ids": [[r["arm"], r["id"]] for r in rows]},
    )
    model = op.baseline.new_student(base)
    reduce_mlp_peak(model, training_only=True)
    peft.set_peft_model_state_dict(model, weights(lora), adapter_name="default")
    model.eval().requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters())
    expected = weights(lora)

    def verify():
        got = peft.get_peft_model_state_dict(model, adapter_name="default")
        assert (
            model.active_adapter == "default"
            and len(got) == len(expected) == 392
            and got.keys() == expected.keys()
        )
        assert all(torch.equal(p.cpu(), expected[k]) for k, p in got.items())

    verify()
    decode(model, tok, rows, out, old, mode)
    verify()
    data.write_json(
        out / "ok.json",
        {
            "binding": binding,
            "n": len(rows),
            "verified": True,
            "sha": data.digest(out / "responses.jsonl"),
        },
    )


if __name__ == "__main__":
    run(sys.argv[1])
