"""Unrestricted greedy ID continuations on both orders of each complete card."""

import sys
from pathlib import Path

import peft
import torch
from transformers import AutoTokenizer

from ...action_distillation.mlp import reduce_mlp_peak
from ..plan_a.train import append, data, op
from ..plan_a.warm import weights
from . import align
from . import record_readout as rr

CUES = (*rr.PREDICATES, "查看记录，你之前做过[")


def decode(model, tok, inputs):
    width = max(map(len, inputs))
    ids = torch.full(
        (len(inputs), width), tok.eos_token_id, device="cuda", dtype=torch.long
    )
    mask = torch.zeros_like(ids)
    for j, p in enumerate(inputs):
        ids[j, -len(p) :] = torch.tensor(p, device="cuda")
        mask[j, -len(p) :] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        values = model.generate(
            ids,
            attention_mask=mask,
            max_new_tokens=8,
            pad_token_id=tok.eos_token_id,
            do_sample=False,
            use_cache=True,
        )
    return values[:, width:].tolist()


@torch.inference_mode()
def run(mode):
    assert __debug__ and mode in ("probe", "full")
    dest = Path("open_" + mode)
    dest.mkdir()
    folder = Path.home() / "opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
    src = Path("inputs/dev.jsonl")
    plans = {
        "uniform": Path("../grounded_opd_bupt_20261215_r1/uniform"),
        "repair": Path("repair"),
        "paired": Path("paired"),
    }
    cfg = {
        "data": data.digest(src),
        "base": op.verified_base(Path("pin"), folder)["base_revision"],
        "arms": {
            a: data.digest(d / "adapter/adapter_model.safetensors")
            for a, d in plans.items()
        },
        "code": data.digest(Path(__file__)),
        "cues": list(CUES),
        "updates": 0,
        "greedy": True,
        "limit": 8,
    }
    probe = mode == "probe"
    if not probe:
        assert cfg == data.read_json(Path("open_probe/ok.json"))["binding"]
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = op.baseline.new_student(folder)
    reduce_mlp_peak(model, training_only=True)
    rows = [x for x in data.read_jsonl(src) if rr.pair(x["public"])]
    assert len(rows) == 110
    if probe:
        rows = rows[:4]
    n = 0
    for arm, prior in plans.items():
        assert (
            cfg["arms"][arm]
            == data.read_json(prior / "generate/config.json")["adapter_sha256"]
        )
        expected = weights(prior / "adapter")
        peft.set_peft_model_state_dict(model, expected, adapter_name="default")
        model.eval().requires_grad_(False)

        def verify(expected=expected):
            got = peft.get_peft_model_state_dict(model, adapter_name="default")
            assert not any(p.requires_grad for p in model.parameters())
            assert (
                model.active_adapter == "default" and len(got) == len(expected) == 392
            )
            assert got.keys() == expected.keys() and all(
                torch.equal(p.cpu(), expected[k]) for k, p in got.items()
            )

        verify()
        for rev in (False, True):
            for cue in CUES:
                prompts = [
                    op.ids(tok, align.reverse(x["public"]) if rev else x["public"])
                    + tok.encode(cue, add_special_tokens=False)
                    for x in rows
                ]
                for start in [0, *range(4, len(rows), 8)]:
                    batch = prompts[start : start + (4 if not start else 8)]
                    for i, (p, s) in enumerate(
                        zip(batch, decode(model, tok, batch), strict=True), start
                    ):
                        append(
                            dest / "responses.jsonl",
                            {
                                "id": rows[i]["id"],
                                "arm": arm,
                                "reverse": rev,
                                "cue": cue,
                                "prompt": p,
                                "tokens": s,
                                "text": tok.decode(s, skip_special_tokens=False),
                            },
                        )
                        n += 1
                print(arm, rev, cue, n, flush=True)
        verify()
    data.write_json(
        dest / "ok.json",
        {"binding": cfg, "n": n, "sha": data.digest(dest / "responses.jsonl")},
    )


if __name__ == "__main__":
    run(sys.argv[1])
