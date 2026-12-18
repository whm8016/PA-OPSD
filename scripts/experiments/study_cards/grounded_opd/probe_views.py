"""Zero-update readout and free generation from public development messages."""

import sys
from pathlib import Path

import peft
import torch
from transformers import AutoTokenizer

from ...action_distillation.mlp import reduce_mlp_peak
from ..plan_a.train import append, data, generate, op
from ..plan_a.warm import weights
from . import align
from . import record_readout as rr


def logp(model, prefix, ids, check):
    logits = op.logits(model, prefix, ids)
    target = torch.tensor(ids, device=logits.device)
    score = logits.float().log_softmax(-1).gather(1, target[:, None]).flatten()
    errors = []
    if check:
        # Independently score each continuation from the final logit of its prefix.
        for j, v in enumerate(ids):
            y = op.logits(model, prefix + ids[:j], [v])[0].float()
            other = y[v] - torch.logsumexp(y, 0)
            errors.append((other - score[j]).abs().item())
    return score.tolist(), errors


def grid(model, tok, item, check):
    enc = lambda t: tok.encode(t, add_special_tokens=False)
    cells = []
    prefixes = []
    errors = []
    suffixes = [enc(q + "]") for q in item["options"]]
    for view in item["views"]:
        p = op.ids(tok, view)
        order = []
        for text in rr.PREDICATES:
            prefix = p + enc(text)
            prefixes.append(prefix)
            values = []
            for q, ids in zip(item["options"], suffixes, strict=True):
                assert enc(text + q + "]") == enc(text) + ids
                scores, probe_errors = logp(model, prefix, ids, check)
                values.append(scores)
                errors.extend(probe_errors)
            order.append(values)
        cells.append(order)
    return {
        "cells": cells,
        "single_prefix_abs_diff": errors,
        "metrics": rr.metrics(cells),
        "prefixes": prefixes,
        "suffixes": suffixes,
    }


@torch.inference_mode()
def run(arm, mode):
    assert (
        __debug__
        and arm in ("uniform", "paired", "repair")
        and mode in ("probe", "full")
    )
    out = Path(arm + "_" + mode)
    out.mkdir()
    prior = (
        Path("../grounded_opd_bupt_20261215_r1/uniform")
        if arm == "uniform"
        else Path(arm)
    )
    adapter = prior / "adapter"
    base = Path.home() / "opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
    cache = prior / "generate/responses.jsonl"
    dataset = Path("inputs/dev.jsonl")
    rows = data.read_jsonl(dataset)
    old = data.read_jsonl(cache)
    assert len(rows) == len(old) == 140
    binding = {
        "base": op.verified_base(Path("pin"), base)["base_revision"],
        "adapter": data.digest(adapter / "adapter_model.safetensors"),
        "cache": data.digest(cache),
        "data": data.digest(dataset),
        "code": [data.digest(Path(q)) for q in (__file__, rr.__file__, align.__file__)],
        "batch": 4,
        "limit": 192,
        "greedy": True,
        "updates": 0,
    }
    assert (
        binding["adapter"]
        == data.read_json(prior / "generate/config.json")["adapter_sha256"]
    )
    assert (
        binding["data"] == data.read_json(Path("inputs/manifest.json"))["hashes"]["dev"]
    )
    if mode == "full":
        assert data.read_json(Path(arm + "_probe/ok.json"))["binding"] == binding
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = op.baseline.new_student(base)
    reduce_mlp_peak(model, training_only=True)
    peft.set_peft_model_state_dict(model, weights(adapter), adapter_name="default")
    model.eval().requires_grad_(False)
    expected = weights(adapter)

    def verify():
        got = peft.get_peft_model_state_dict(model, adapter_name="default")
        assert not any(p.requires_grad for p in model.parameters())
        assert model.active_adapter == "default" and len(got) == len(expected) == 392
        assert got.keys() == expected.keys() and all(
            torch.equal(p.cpu(), expected[k]) for k, p in got.items()
        )

    verify()
    examples = []
    for r, x in zip(rows, old, strict=True):
        assert r["id"] == x["id"] and r["prediction"] == x["prediction"]
        assert op.ids(tok, r["public"]) == x["prompt"]
        item = rr.pair(r["public"])
        if item:
            examples.append((r["id"], item))
    assert len(examples) == 110
    probe = mode == "probe"
    for j, (key, item) in enumerate(examples[:4] if probe else examples):
        row = grid(model, tok, item, probe and j == 0)
        append(
            out / "grid.jsonl",
            dict(id=key, options=item["options"], two=item["two"], **row),
        )
        if j % 10 == 0:
            print("grid", j + 1, flush=True)
    count = 4 if probe else 140
    for i in range(0, count, 4):
        batch = rows[i : i + 4]
        prompts = [
            op.ids(tok, r["public"] if probe else align.reverse(r["public"]))
            for r in batch
        ]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seqs = generate(model, prompts, tok)
        for j, (r, p, s) in enumerate(zip(batch, prompts, seqs, strict=True)):
            if probe:
                assert s == old[i + j]["tokens"] and p == old[i + j]["prompt"]
            append(
                out / "responses.jsonl",
                {
                    "id": r["id"],
                    "prompt": p,
                    "tokens": s,
                    "content": tok.decode(s, skip_special_tokens=True),
                    "prediction": r["prediction"],
                },
            )
        print("decode", i + 4, flush=True)
    verify()
    data.write_json(
        out / "ok.json",
        {
            "binding": binding,
            "n": count,
            "sha": data.digest(out / "responses.jsonl"),
            "grid": data.digest(out / "grid.jsonl"),
        },
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
