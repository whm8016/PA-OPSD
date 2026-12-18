"""Replay real 7B trajectories through the production step on a small random CPU Qwen2."""

import json
import os
from pathlib import Path
import sys
import gc

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import peft
from transformers import AutoTokenizer, Qwen2ForCausalLM, Qwen2Config
from .swap_train import step, op, warm
from ..lesson_rank.pack import OLD, read, sha, load
from ..citation_alias.prepare import TOK


def params(model):
    return {
        k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad
    }


def make():
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=152064,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        use_cache=False,
    )
    net = Qwen2ForCausalLM(cfg)
    opt = peft.LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
        bias="none",
    )
    net = peft.get_peft_model(net, opt)
    # Make both factors nonzero, like a warm start.
    with torch.no_grad():
        for n, p in net.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.02)
    return net


def run(prep, out):
    assert __debug__
    out.mkdir()
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(TOK.parent, local_files_only=True)
    rows = read(OLD / "panel01/train.jsonl")[:4]
    logged = read(OLD / "uniform/rollouts.jsonl")[:4]
    for t, z, c in zip(rows, logged, read(prep / "choices.jsonl")[:4], strict=True):
        assert z["id"] == t["id"] == c["id"]
        assert z["prompt"] == op.ids(tok, t["public"]) and z["teacher"] == op.ids(
            tok, t["teacher"]
        )
        t["choices"] = c["choices"]
    ss = [z["tokens"] for z in logged]
    parent = out / "parent"
    make().save_pretrained(parent, save_embedding_layers=False)
    report = {
        "kind": "random-Qwen2-4layers-CPU, real logged 7B prefixes, no new sampling",
        "parent": sha(parent / "adapter_model.safetensors"),
        "choices": sha(prep / "choices.jsonl"),
        "tokens": list(map(len, ss)),
        "ids": [v["id"] for v in rows],
    }
    versions = []
    runs = []
    for name in ("repeat", "swap"):
        folder = out / name
        folder.mkdir()
        model = make()
        warm.initialize(model, parent)
        before = params(model)
        assert len(before) == 56
        frozen = {
            n: p.detach().clone()
            for n, p in model.named_parameters()
            if not p.requires_grad
        }
        for n, v in before.items():
            assert ".default." in n
            ref = frozen[n.replace(".default.", ".snapshot.")]
            assert torch.equal(v, ref)
        ps = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(ps, lr=5e-5, weight_decay=0)
        print("step", name, flush=True)
        step(model, tok, rows, name, opt, ps, folder, 1, replay=ss)
        after = params(model)
        for n, v in model.named_parameters():
            if n in frozen:
                assert (
                    not v.requires_grad and v.grad is None and torch.equal(frozen[n], v)
                )
            else:
                assert v.grad is not None and torch.isfinite(v.grad).all()
        assert all(opt.state[p]["step"].item() == 1 for p in ps)
        delta = (
            sum(
                (v.double() - before[k].double()).square().sum().item()
                for k, v in after.items()
            )
            ** 0.5
        )
        versions.append(after)
        count = sum(not torch.equal(v, before[k]) for k, v in after.items())
        assert delta > 0 and count > 0
        tr = read(folder / "rollouts.jsonl")
        runs.append(tr)
        for t, z in zip(tr, logged, strict=True):
            assert all(
                t[k] == z[k] for k in ("prompt", "teacher", "tokens", "gold", "id")
            )
        slots = [z["decision"] for z in tr if z["decision"]]
        assert len(slots) == 1 and slots[0]["k"] == 17 and slots[0]["norm"] > 0
        rec = read(folder / "steps.jsonl")[0]
        model.eval()
        model.save_pretrained(
            folder / "adapter",
            selected_adapters=["default"],
            save_embedding_layers=False,
        )
        with torch.no_grad():
            p = tr[0]["prompt"]
            test = tr[0]["tokens"][:18]
            y = op.logits(model, p, test)
            assert torch.allclose(
                y[-1], op.logits(model, p + test[:-1], [tok.eos_token_id])[0], atol=2e-6
            )
            model.load_adapter(folder / "adapter", adapter_name="copy")
            model.set_adapter("copy")
            model.eval()
            assert torch.equal(y, op.logits(model, p, test))
        report[name] = dict(
            delta=delta,
            changed=count,
            grad=rec["grad"],
            logit_change=rec["logit_delta"],
            teacher_equal=True,
            reload=True,
            slot=slots[0],
        )
        print(report[name], flush=True)
        del model, ps, opt, frozen
        gc.collect()
    for i, (a, b) in enumerate(zip(*runs, strict=True)):
        assert all(
            a[k] == b[k]
            for k in ("ce", "ce_gradient", "prompt", "kl", "tokens", "gold", "teacher")
        )
        assert [
            j
            for j, (u, v) in enumerate(
                zip(a["online_gradient"], b["online_gradient"], strict=True)
            )
            if u != v
        ] == []
        if i == 0:
            assert a["second_prompt"] == a["prompt"] != b["second_prompt"]
            assert a["decision"]["other"] != b["decision"]["other"]
            assert a["decision"]["other"]["student"] == a["decision"]["student"]
            assert a["decision"]["other"]["norm"] == a["decision"]["norm"]
        else:
            assert a["second_prompt"] is b["second_prompt"] is None
    diff = (
        sum(
            (v.double() - versions[0][k].double()).square().sum().item()
            for k, v in versions[1].items()
        )
        ** 0.5
    )
    assert diff > 0
    report["between"] = diff
    report["code"] = {
        k: sha(Path(__file__).with_name(k)) for k in ("run.py", "branch.py", "swap_train.py", "swap_core.py", "swap_check.py")
    }
    (out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), "utf8"
    )
    print("passed", diff)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
