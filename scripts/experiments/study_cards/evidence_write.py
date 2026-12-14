"""Run the same released writer on the selected public material in each arm."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from . import bridge_opd as b
from .content_opsd import ids
from .evidence_policy import qid, split


def make(r, scores):
    c, h = split(r)
    choice = max(((scores[f"[{qid(c)}]-[{k}]"], k) for k in h), default=(0, None))
    key = choice[1] if choice[0] >= 0.5 else None
    base = r["public"][1]["content"]
    dx = base.split("\n预测诊断：")[1].split("\n请直接")[0]
    evidence = (
        (
            "这位学生确实做对过以下一道旧题。\n"
            + h[key]
            + "\n先用一句话点出这道旧题的具体情境和可迁移的数学关系，再将同一关系用到当前题。只知道旧题做对过，不能推测当时解法。"
        )
        if key
        else "没有可安全引用的旧题。直接引导当前题，禁止回忆或描述学生的过去。"
    )
    u = f"当前题\n{c}\n预测诊断：{dx}\n{evidence}\n指明当前题可执行的数学第一步，最后只问一个具体问题。三句话以内，不给答案，不提诊断。"
    return key, [r["public"][0], {"role": "user", "content": u}]


def run(args):
    root = args.out
    root.mkdir()
    assert b.data.digest(Path("packet/dev.jsonl")) == b.DEV
    base = b.op.verified_base(Path("pin"), args.model)
    dev = b.packet_rows(Path("packet"), "dev")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = b.op.baseline.new_student(args.model)
    adapter = Path("../bridge_opd_20261213_r3/online/adapter")
    sha = b.data.digest(adapter / "adapter_model.safetensors")
    assert sha == "fb4d8eb48c94939a2dc7b097d511b4963d4bbf2c5e2cb9b8aa15b22111801be1"
    model.load_adapter(adapter, adapter_name="writer")
    model.set_adapter("writer")
    model.eval()
    cache = {}
    b.data.write_json(
        root / "config.json",
        {
            "writer": sha,
            "base": base["base_revision"],
            "dev": b.DEV,
            "code": b.data.digest(Path(__file__)),
            "batch": 4,
            "greedy": True,
            "limit": 192,
        },
    )
    for stage, arm in enumerate(
        [args.arms[0]] + args.arms if args.staged else args.arms
    ):
        if args.staged and stage == 1:
            import time

            for _ in range(900):
                if (root / "approved").exists():
                    break
                time.sleep(1)
            else:
                raise TimeoutError("Missing local audit")
            cache.clear()
        path = Path(arm) / "student.jsonl"
        scores = {r["pair"]: r["score"] for r in b.data.read_jsonl(path)}
        assert len(scores) == 173
        plans = []
        for i, r in enumerate(dev):
            key, chat = make(r, scores)
            p = ids(tok, chat)
            plans.append(
                {
                    "id": r["id"],
                    "prediction": r["prediction"],
                    "selected": key,
                    "prompt": p,
                    "chat": chat,
                }
            )
        if args.smoke or (args.staged and stage == 0):
            if args.staged:
                arm = "pilot"
            plans = [
                p
                for val in (True, False)
                for p in [p for p in plans if bool(p["selected"]) == val][:2]
            ]
            assert len(plans) == 4
        with (
            (root / (arm + ".jsonl")).open("x", encoding="utf8") as f,
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            for i in range(0, len(plans), 4):
                batch = plans[i : i + 4]
                missing = [
                    p["prompt"] for p in batch if tuple(p["prompt"]) not in cache
                ]
                if missing:
                    seq = b.generate(model, missing, tok)
                    for p, s in zip(missing, seq, strict=True):
                        cache[tuple(p)] = s
                for rec in batch:
                    s = cache[tuple(rec["prompt"])]
                    rec.update(
                        tokens=s, content=tok.decode(s, skip_special_tokens=True)
                    )
                    print(json.dumps(rec, ensure_ascii=False), file=f)
                f.flush()
                print(arm, i + len(batch), len(cache), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--arms", nargs="+", default=["online", "fixed", "sft"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--staged", action="store_true")
    run(ap.parse_args())
