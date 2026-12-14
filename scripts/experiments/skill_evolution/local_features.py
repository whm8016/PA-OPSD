"""Frozen offline Qwen2.5-0.5B features from the same public prompt tokens as 7B."""

import json
import sys
import time
from pathlib import Path

import torch
from aggregate import read, root
from cases import cases, chat, when
from prepare import digest

revision = "7ae557604adf67be50417f59c2c2f167def9a775"
expected = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"


def kc_chat(x):
    hist = "\n".join(
        f"{when(z[0])}  知识点[{c}]  {['错误', '正确'][z[2]]}"
        for z, c in zip(x["history"], x["concepts"], strict=True)
    )
    prompt = f"本次错题 知识点[{x['skill']}] {x['stem']}\n历史卡（顺序不定）\n{hist}\n依据卡中最近一次同知识点作答选择辅导动作。A 上次该知识点答对，先请学生回忆做法；B 上次该知识点答错，先分步排查；C 卡中没有该知识点，不声称以前做过，直接从题意入手。\n只输出动作字母。"
    return [
        {"role": "system", "content": "你是小学数学导师，根据记录选择下一步教学动作。"},
        {"role": "user", "content": prompt},
    ]


def panel(name):
    if name in ["external01", "fresh01"]:
        data = root / (name + ".json")
        r = root / (
            "locked01/evolve2_kc.json"
            if name == "external01"
            else "fresh_eval01/random42_kc.json"
        )
        return read(data), kc_chat, r, "tokens", data
    paths = {
        "final": "locked01/evolve2.json",
        "source1": "probe02/source.json",
        "source2": "round02/source.json",
        "source3": "round03/source.json",
    }
    r = paths.get(name)
    key = "tokens"
    if name.startswith("learn"):
        i = name[-1]
        r = f"round0{i}/uniform42_r{i}_targets.json"
        key = "public"
    if name.startswith("confirm"):
        r = "round0" + name[-1] + "/before.json"
    data = root / "data03" / (name + ".json")
    return [x for u in read(data) for x in cases(u)], chat, root / r, key, data


def main(out, smoke):
    torch.set_num_threads(9)
    torch.set_num_interop_threads(1)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out.mkdir(exist_ok=False, parents=True)
    model = (
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots"
        / revision
    )
    assert digest(model / "model.safetensors") == expected

    def save(n, o):
        (out / (n + ".json")).write_text(
            json.dumps(o, ensure_ascii=False, indent=1), encoding="utf8"
        )

    files = {str(f): digest(f) for f in model.iterdir() if f.is_file()}
    save(
        "config",
        {
            "files": files,
            "code": digest(Path(__file__)),
            "updates": 0,
            "api": 0,
            "device": "cpu",
            "smoke": smoke,
            "threads": 9,
            "batch": 12,
            "dtype": "bfloat16",
        },
    )
    tok = AutoTokenizer.from_pretrained(
        model, local_files_only=True, padding_side="left"
    )
    net = (
        AutoModelForCausalLM.from_pretrained(
            model,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
    )
    assert [tok.encode(a, add_special_tokens=False) for a in "ABC"] == [
        [32],
        [33],
        [34],
    ]
    for name in (
        ["learn1", "external01"]
        if smoke
        else [
            "learn1",
            "learn2",
            "learn3",
            "external01",
            "fresh01",
            "final",
            "source1",
            "source2",
            "source3",
            "confirm1",
            "confirm2",
            "confirm3",
        ]
    ):
        t = time.perf_counter()
        rows, fmt, ref, key, data = panel(name)
        q = read(ref)
        if smoke:
            rows, q = rows[:6], q[:6]
        ids = []
        for x, z in zip(rows, q, strict=True):
            assert (
                x["id"] == z["id"]
                and z["g"] == x["g"]
                and fmt(x) == fmt(dict(x, g=-99))
            )
            prompt = tok.apply_chat_template(
                fmt(x), tokenize=False, add_generation_prompt=True
            )
            seq = tok.encode(prompt, add_special_tokens=False)
            assert (
                seq == z[key] and len(seq) <= 1024 and seq[-3:] == [151644, 77091, 198]
            ), (name, x["id"], seq[:10], z[key][:10])
            ids.append(seq)
        save(
            name + "_inputs",
            {
                "ids": [x["id"] for x in rows],
                "data": digest(data),
                "reference": digest(ref),
                "tokens": ids,
            },
        )
        features = []
        for start in range(0, len(ids), 12):
            batch = ids[start : start + 12]
            length = max(map(len, batch))
            a = torch.tensor(
                [[tok.pad_token_id] * (length - len(x)) + x for x in batch]
            )
            m = torch.tensor([[0] * (length - len(x)) + [1] * len(x) for x in batch])
            args = {
                "input_ids": a,
                "attention_mask": m,
                "position_ids": (m.cumsum(1) - 1).clamp_min(0),
                "use_cache": False,
            }
            with torch.inference_mode():
                h = net.model(**args).last_hidden_state[:, -1:].contiguous()
                logits = net.lm_head(h)[:, 0, :].float()
                if start == 0:
                    direct = net(**args, logits_to_keep=1).logits[:, 0, :].float()
                    assert torch.equal(logits, direct)
                raw = logits.argmax(1)
                value = torch.cat(
                    [h[:, 0].float(), logits[:, 32:35], raw[:, None].float()], dim=1
                )
                assert torch.isfinite(value).all()
                features.append(value)
            if start % 120 == 0:
                print(
                    name, start, len(ids), round(time.perf_counter() - t, 2), flush=True
                )
        path = out / (name + ".pt")
        torch.save(torch.cat(features), path)
        save(
            name + "_result",
            {
                "n": len(ids),
                "sha": digest(path),
                "direct_check": True,
                "max_length": max(map(len, ids)),
                "seconds": time.perf_counter() - t,
            },
        )
        print("complete", name, len(ids), round(time.perf_counter() - t, 2), flush=True)
    assert digest(model / "model.safetensors") == expected
    save("complete", {"frozen": True, "updates": 0})


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--smoke" in sys.argv)
