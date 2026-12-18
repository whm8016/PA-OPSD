"""Two-operation contrast and unrestricted teaching from the same public prompts."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from scripts.experiments.study_cards.plan_a.train import check, data, generate, op


def verify_adapter(net, arm, folder):
    check(not net.training and net.active_adapter == arm, "active arm")
    saved = load_file(str(folder / "adapter_model.safetensors"))
    check(len(saved) == 392, "adapter size")
    for name, param in net.named_parameters():
        check(not param.requires_grad and param.grad is None, "not frozen")
        key = "." + arm + "."
        if key in name:
            check(
                torch.equal(param.cpu(), saved.pop(name.replace(key, "."))),
                "bad tensor",
            )
    check(not saved, "unverified weights")


@torch.inference_mode()
def run(mode):
    assert mode in ("smoke", "full") and __debug__
    cfg = data.read_json(Path("direction_config.json"))
    for k, digest in cfg["hashes"].items():
        check(data.digest(Path(k)) == digest, "source " + k)
    rows = data.read_jsonl(Path("direction_inputs.jsonl"))
    check(
        len(rows) == 256 and all(r["index"] == i for i, r in enumerate(rows)),
        "direction inputs",
    )
    base = Path.home() / "opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
    check(op.verified_base(Path("pin"), base)["base_revision"] == cfg["base"], "base")
    if mode == "full":
        old = data.read_json(Path("direction_smoke/receipt.json"))
        check(old["items"] == 8 and old["config"] == cfg, "smoke")
    out = Path("direction_" + mode)
    out.mkdir()
    rows = rows[:4] if mode == "smoke" else rows
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    net = op.baseline.new_student(base)
    n = 0
    generated = 0
    with (out / "measurements.jsonl").open("x", encoding="utf8") as fo:
        for arm, src in cfg["arms"].items():
            folder = Path(src["path"])
            check(
                data.digest(folder / "adapter_model.safetensors") == src["sha"],
                "adapter",
            )
            check(
                data.digest(folder / "adapter_config.json") == src["meta"],
                "adapter settings",
            )
            net.load_adapter(str(folder), adapter_name=arm, is_trainable=False)
            net.set_adapter(arm)
            net.requires_grad_(False)
            net.eval()
            verify_adapter(net, arm, folder)
            for i in range(0, len(rows), 4):
                batch = rows[i : i + 4]
                answers = [None] * 4
                if i < 32:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        answers = generate(net, [r["head"] for r in batch], tok)
                for r, tokens in zip(batch, answers, strict=True):
                    obs = []
                    for case in r["requests"]:
                        ids = case["ids"]
                        p = r["head"] + case["prefix"]
                        check(
                            len(ids) == 2 and max(ids) < net.config.vocab_size, "tokens"
                        )
                        # op.logits uses prompt+response[:-1]. No operator is visible.
                        z = op.logits(net, p, [tok.eos_token_id])[0].float()
                        check(not z.requires_grad and torch.isfinite(z).all(), "logits")
                        if r["index"] < 4:
                            check(
                                torch.equal(z, op.logits(net, p, ids[:1])[0].float()),
                                "label leak",
                            )
                        v = z[ids]
                        obs.append(
                            {
                                "logits": v.tolist(),
                                "ranks": [int(1 + (z > u).sum()) for u in v],
                                "logp": z.log_softmax(-1)[ids].tolist(),
                                "top": int(z.argmax()),
                            }
                        )
                    ans = None
                    if tokens is not None:
                        generated += 1
                        ans = {
                            "tokens": tokens,
                            "text": tok.decode(tokens, skip_special_tokens=True),
                        }
                    print(
                        json.dumps(
                            {
                                "arm": arm,
                                "index": r["index"],
                                "values": obs,
                                "free": ans,
                            },
                            ensure_ascii=False,
                            allow_nan=False,
                        ),
                        file=fo,
                        flush=True,
                    )
                    n += 1
                if i < 32 or (i + 4) % 32 == 0:
                    print(arm, i + 4, flush=True)
            verify_adapter(net, arm, folder)
            check(
                data.digest(folder / "adapter_model.safetensors") == src["sha"],
                "changed",
            )
    data.write_json(
        out / "receipt.json",
        {
            "config": cfg,
            "mode": mode,
            "updates": 0,
            "items": n,
            "generated": generated,
            "output": data.digest(out / "measurements.jsonl"),
        },
    )


if __name__ == "__main__":
    run(sys.argv[1])
