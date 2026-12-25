"""Frozen Content teacher comparison on annotated training histories."""

import argparse
import csv
import json
import random
from pathlib import Path

from .content_compare import data, generate, packet_rows

ARMS = ("public", "old", "instruction", "old_instruction", "linked")
GUIDE = (
    "请先用一句话点出一条确实做对且相关的旧题的具体情境，讲清新旧题的数学联系或变化，再按指定策略问一个本题能动手的小问题。"
    "若没有合适记录就只问本题。不说题号，不猜以前的解法，不泄露备课材料。"
)
TRAIN = "a9504fc6a9332d4e394f1bd0d319df4dd937deed48ada7f4f7b5388ba8b9bfea"


def select(history, cur, link):
    from scripts.experiments.diagnoser_evidence.evidence import fields

    target = fields(cur)
    if str(target["qid"]) != link["qid"]:
        raise ValueError("Wrong question")
    if any(fields(h)["date"] >= target["date"] for h in history):
        raise ValueError("Non-past evidence")
    if link["past"] == "-":
        if history:
            raise ValueError("Expected empty card")
        return "没有可引用的旧题，不能描述学生以往的表现。"
    matches = [h for h in history if str(fields(h)["qid"]) == link["past"]]
    if (
        len(matches) != 1
        or fields(matches[0])["result"] != "正确"
        or link["past"] == link["qid"]
    ):
        raise ValueError("Ambiguous, incorrect or repeated evidence")
    return (
        f"证据：卡中[{link['past']}]答对，本题答错。只支持调用已有经验，不确定具体错因。"
        f"\n联系：{link['bridge']}\n引导：{link['action']}"
    )


def views(row, note):
    from .content_opsd import teacher_messages

    public = row["public"]
    old = teacher_messages(row, "step_reference")

    def append(chat, text):
        return [chat[0], dict(chat[1], content=chat[1]["content"] + "\n" + text)]

    return {
        "public": public,
        "old": old,
        "instruction": append(public, GUIDE),
        "old_instruction": append(old, GUIDE),
        "linked": append(old, GUIDE + "\n" + note),
    }


def prepare(packet, source, links, out):
    import numpy as np

    from .classifier_content import features, unpack
    from .content_opsd import messages

    train = packet_rows(packet, "train")
    data.verify(source)
    src = {
        r["sample_id"]: r
        for f in ("sft_memory_first.jsonl", "stage2.jsonl")
        for r in data.read_jsonl(source / f)
    }
    if (
        data.digest(packet / "train.jsonl") != TRAIN
        or len(src) != 560
        or set(src) != {r["id"] for r in train}
    ):
        raise ValueError("Training packet differs")
    with links.open(encoding="utf8") as stream:
        notes = list(csv.DictReader(stream, delimiter="\t"))
    cases = []
    for link in notes:
        row = train[int(link["row"])]
        current, hist = unpack(src[row["id"]])
        _, card, _ = features(current, hist, (np.zeros(0), np.zeros(0)))
        if messages(current, dict(row, card=card)) != row["public"]:
            raise ValueError("Public messages differ from source")
        note = select(card["可引用历史"], current, link)
        cases.append(
            {
                "id": row["id"],
                "qid": link["qid"],
                "prediction": row["prediction"],
                "past": link["past"],
                "views": views(row, note),
            }
        )
    picked = [src[c["id"]] for c in cases]
    if (
        len(cases) != 24
        or sum(c["past"] != "-" for c in cases) != 20
        or any(
            len({data.group_metadata(r)[key] for r in picked}) != 24
            for key in ("uid", "qid", "stem_hash")
        )
    ):
        raise ValueError("Unexpected panel")
    out.mkdir(parents=True, exist_ok=False)
    data.write_rows(out / "cases.jsonl", cases)
    data.write_json(
        out / "design.json",
        {
            "train": TRAIN,
            "links": data.digest(links),
            "cases": data.digest(out / "cases.jsonl"),
            "code": data.digest(Path(__file__)),
            "arms": ARMS,
            "seed": 42,
            "overlap_with_dev": data.overlaps(
                picked, data.read_jsonl(source / data.DEV_PROMPTS)
            ),
            "primary": "20 paired linked vs old_instruction. Blind audit: identifiable correct past example + valid math connection + actionable current step, no material error, invented reasoning or final answer.",
            "secondary": "Compare public, instruction and old. Check 4 empty cards separately. No exclusion by length or failure. No official score.",
        },
    )


def validate(plan):
    design = data.read_json(plan / "design.json")
    if design["cases"] != data.digest(plan / "cases.jsonl") or design[
        "code"
    ] != data.digest(Path(__file__)):
        raise ValueError("Changed panel or implementation")
    return data.read_jsonl(plan / "cases.jsonl")


def run(plan, model_path, pin, out):
    import torch
    from transformers import AutoTokenizer

    from . import content_opsd as op

    rows = validate(plan)
    out.mkdir(parents=True, exist_ok=False)
    revision = op.verified_base(pin, model_path)["base_revision"]
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = op.baseline.new_student(model_path)
    model.requires_grad_(False)
    model.eval()
    info = {
        "revision": revision,
        "seed": op.baseline.SEED,
        "steps": 0,
        "judge_calls": 0,
        "plan": data.digest(plan / "design.json"),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "batch": 4,
        "budget": 192,
        "greedy": True,
        "nf4": True,
        "adapter_disabled": True,
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    data.write_json(out / "config.json", info)

    def batch(group, arm):
        prompts = [op.ids(tok, r["views"][arm]) for r in group]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = generate(model, prompts, tok, max_new_tokens=info["budget"])
        return [
            {
                "id": r["id"],
                "arm": arm,
                "prompt": p,
                "tokens": t,
                "content": tok.decode(t, skip_special_tokens=True),
            }
            for r, p, t in zip(group, prompts, outputs, strict=True)
        ]

    with torch.inference_mode(), model.disable_adapter():
        smoke = [batch([rows[0], rows[-1]], arm) for arm in ("public", "linked")]
        data.write_json(out / "smoke.json", smoke)
        if not all(r["content"].strip() for arm in smoke for r in arm) or any(
            a["prompt"] == b["prompt"] for a, b in zip(*smoke)
        ):
            raise ValueError("Short generation failed")
        print("short passed", flush=True)
        with (out / "responses.jsonl").open("x", encoding="utf8") as dst:
            for i in range(0, len(rows), 4):
                for arm in ARMS:
                    for result in batch(rows[i : i + 4], arm):
                        dst.write(json.dumps(result, ensure_ascii=False) + "\n")
                    dst.flush()
                    print(i, arm, flush=True)
    data.write_json(
        out / "done.json",
        {
            "sha": data.digest(out / "responses.jsonl"),
            "peak": torch.cuda.max_memory_allocated(),
        },
    )


def blind(plan, result, out):
    rows = validate(plan)
    if data.read_json(result / "config.json")["plan"] != data.digest(
        plan / "design.json"
    ) or data.read_json(result / "done.json")["sha"] != data.digest(
        result / "responses.jsonl"
    ):
        raise ValueError("Unbound results")
    outputs = data.read_jsonl(result / "responses.jsonl")
    lookup = {(r["id"], r["arm"]): r for r in outputs}
    if len(lookup) != len(outputs) or set(lookup) != {
        (r["id"], a) for r in rows for a in ARMS
    }:
        raise ValueError("Incomplete or duplicate outputs")
    rng = random.Random(42)
    key, blind_rows = [], []
    for r in rows:
        arms = list(ARMS)
        rng.shuffle(arms)
        for a in arms:
            item = lookup[r["id"], a]
            if len(item["tokens"]) > 192:
                raise ValueError("Generation over budget")
            key.append(
                {
                    "index": len(key),
                    "id": r["id"],
                    "arm": a,
                    "length": len(item["tokens"]),
                }
            )
        blind_rows.append(
            {
                "public": r["views"]["public"][1]["content"],
                "outputs": {
                    str(k["index"]): lookup[r["id"], k["arm"]]["content"]
                    for k in key[-len(arms) :]
                },
            }
        )
    out.mkdir(parents=True, exist_ok=False)
    data.write_rows(out / "anonymous.jsonl", blind_rows)
    data.write_rows(out / "mapping.jsonl", key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for func, args in [
        (prepare, "packet source links out"),
        (run, "plan model_path pin out"),
        (blind, "plan result out"),
    ]:
        sub = subs.add_parser(func.__name__)
        for name in args.split():
            sub.add_argument(name, type=Path)
    values = vars(parser.parse_args())
    {"prepare": prepare, "run": run, "blind": blind}[values.pop("action")](**values)
