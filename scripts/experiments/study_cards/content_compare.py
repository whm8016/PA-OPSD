"""Run independent on-policy Content arms and export paired, blinded responses."""

import argparse
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.experiments.gold_evidence_first import data

PREFIX = "scripts.experiments.study_cards."
CONTENT_LIMIT = 512
ARMS = {
    "base": None,
    "jsd": ("jsd", "step"),
    "forward_kl": ("forward_kl", "step"),
    "reverse_kl": ("reverse_kl", "step"),
    "reference": ("jsd", "step_reference"),
}
# Authored against the question and worked solution; held constant across teacher views.
PROBES = {
    "448": ("先找和 AE 垂直的那条底边。", "答案是4厘米。"),
    "3645": ("先从一个顶点出发，想一想能把多边形分成几个三角形。", "答案是九边形。"),
    "2288": ("先从总和中减去余数，再用除数表示剩余的两部分。", "被除数是1979。"),
    "2673": ("先看看拉动木框以后，平行边之间的垂直距离怎样变化。", "选B。"),
}


def panel(rows, phase):
    if phase in {"formal", "extended"}:
        return rows
    ordered = list(rows)
    random.Random(42).shuffle(ordered)
    return ordered[: 4 if phase == "short" else 32]


def packet_rows(packet, split):
    path = packet / (split + ".jsonl")
    manifest = data.read_json(packet / "manifest.json")
    if (
        manifest.get("schema") != "router-content-v1"
        or data.digest(path) != manifest["hashes"][split]
    ):
        raise ValueError("Unexpected Content packet")
    rows = data.read_jsonl(path)
    if len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Duplicate Content row")
    return rows


def probe_cases(rows):
    selected = []
    for qid, pair in PROBES.items():
        choices = [r for r in rows if f"当前题\n[{qid}]\n" in r["public"][1]["content"]]
        selected.append((next((r for r in choices if r["example"]), choices[0]), pair))
    return selected


def worker(args):
    import torch
    from transformers import AutoTokenizer

    from . import content_opsd as op

    args.out.mkdir(parents=True, exist_ok=False)
    info = op.verified_base(args.pin, args.model)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = op.baseline.new_student(args.model)
    model.eval()
    info = {
        "base_revision": info["base_revision"],
        "manifest": data.digest(args.packet / "manifest.json"),
        "arm": args.arm,
        "phase": args.phase,
        "greedy": True,
        "max_new_tokens": CONTENT_LIMIT,
    }
    info["batch_size"] = 4 if args.phase == "extended" else 1
    if args.adapter:
        model.load_adapter(args.adapter, adapter_name="tested")
        model.set_adapter("tested")
        model.eval()
        info["adapter_sha256"] = data.digest(args.adapter / "adapter_model.safetensors")
    data.write_json(args.out / "config.json", info)
    with torch.inference_mode():
        if args.phase == "probe":
            trials = []
            for row, pair in probe_cases(packet_rows(args.packet, "train")):
                for view in ("public", "step", "step_reference"):
                    chat = (
                        row["public"]
                        if view == "public"
                        else op.teacher_messages(row, view)
                    )
                    prompt = op.ids(tok, chat)
                    scores = []
                    for answer in pair:
                        tokens = tok.encode(answer, add_special_tokens=False)
                        with model.disable_adapter():
                            logits = op.logits(model, prompt, tokens)
                        logp = logits.float().log_softmax(-1)
                        scores.append(logp[range(len(tokens)), tokens].mean().item())
                    trials.append(
                        {
                            "id": row["id"],
                            "view": view,
                            "candidates": pair,
                            "mean_logp": scores,
                            "next_step_minus_answer": scores[0] - scores[1],
                        }
                    )
            data.write_rows(args.out / "probe.jsonl", trials)
            return
        rows = panel(packet_rows(args.packet, "dev"), args.phase)
        with (args.out / "responses.jsonl").open("x", encoding="utf8") as file:
            size = info["batch_size"]
            for offset in range(0, len(rows), size):
                batch = rows[offset : offset + size]
                prompts = [op.ids(tok, row["public"]) for row in batch]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if args.adapter:
                        tokens = generate(model, prompts, tok)
                    else:
                        with model.disable_adapter():
                            tokens = generate(model, prompts, tok)
                for row, sequence in zip(batch, tokens, strict=True):
                    record = {
                        "id": row["id"],
                        "prediction": row["prediction"],
                        "tokens": sequence,
                        "content": tok.decode(sequence, skip_special_tokens=True),
                    }
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                file.flush()


def generate(model, prompts, tok, *, max_new_tokens=CONTENT_LIMIT):
    import torch

    width = max(map(len, prompts))
    if type(max_new_tokens) is not int or max_new_tokens <= 0 or width + max_new_tokens > 32768:
        raise ValueError("Generation exceeds context")
    device = next(model.parameters()).device
    pad = tok.eos_token_id
    inputs = torch.full((len(prompts), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(inputs)
    for i, tokens in enumerate(prompts):
        inputs[i, -len(tokens) :] = torch.tensor(tokens, device=device)
        mask[i, -len(tokens) :] = 1
    seq = model.generate(
        inputs,
        attention_mask=mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad,
        use_cache=True,
    )
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos or [pad])
    responses = []
    for tokens in seq[:, width:].tolist():
        length = next((i + 1 for i, t in enumerate(tokens) if t in stops), len(tokens))
        responses.append(tokens[:length])
    return responses


def export(packet, root, phase):
    rows = panel(packet_rows(packet, "dev"), phase)
    expected = [(r["id"], r["prediction"]) for r in rows]
    readings = {}
    for arm in ARMS:
        values = data.read_jsonl(root / arm / "generate/responses.jsonl")
        conf = data.read_json(root / arm / "generate/config.json")
        if (
            [(r["id"], r["prediction"]) for r in values] != expected
            or conf["manifest"] != data.digest(packet / "manifest.json")
            or conf["arm"] != arm
            or conf["phase"] != phase
        ):
            raise ValueError(f"Unpaired responses in {arm}")
        readings[arm] = values
    blind, key = [], []
    rng = random.Random(42)
    for i, row in enumerate(rows):
        arms = list(ARMS)
        rng.shuffle(arms)
        blind.append(
            {
                "id": row["id"],
                "public": row["public"],
                "candidates": [readings[a][i]["content"] for a in arms],
            }
        )
        key.append({"id": row["id"], "order": arms})
    data.write_rows(root / "blind.jsonl", blind)
    data.write_rows(root / "key.jsonl", key)
    data.write_json(
        root / "summary.json",
        {
            "n": len(rows),
            "empty": {
                a: sum(not r["content"].strip() for r in v) for a, v in readings.items()
            },
            "judge_calls": 0,
        },
    )


def launch(args):
    devices = args.devices.split(",")
    if any(not d.isdecimal() for d in devices) or len(set(map(int, devices))) != len(
        devices
    ):
        raise ValueError("Expected unique CUDA device indices")
    packet_rows(args.packet, "train")
    packet_rows(args.packet, "dev")
    args.out.mkdir(parents=True, exist_ok=False)
    common = [
        "--model",
        str(args.model),
        "--pin",
        str(args.pin),
        "--packet",
        str(args.packet),
    ]
    arms = ["base"] if args.phase == "probe" else list(ARMS)

    def run_lane(lane):
        device = devices[lane]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        for arm in arms[lane :: len(devices)]:
            dest = args.out / arm
            dest.mkdir()

            def call(name, argv, dest=dest):
                with (dest / (name + ".log")).open("x", encoding="utf8") as log:
                    subprocess.run(
                        [sys.executable, "-m", *argv],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )

            adapter = []
            if ARMS[arm]:
                method, view = ARMS[arm]
                call(
                    "train",
                    [
                        PREFIX + "content_opsd",
                        "train",
                        *common,
                        "--out",
                        str(dest / "train"),
                        "--mode",
                        args.phase,
                        "--method",
                        method,
                        "--privilege",
                        view,
                    ],
                )
                adapter = ["--adapter", str(dest / "train/adapter")]
            call(
                "generate",
                [
                    PREFIX + "content_compare",
                    "worker",
                    *common,
                    "--out",
                    str(dest / "generate"),
                    "--phase",
                    args.phase,
                    "--arm",
                    arm,
                    *adapter,
                ],
            )

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(run_lane, range(len(devices))))
    if args.phase != "probe":
        export(args.packet, args.out, args.phase)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["launch", "worker"])
    for name in ("model", "pin", "packet", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--phase",
        required=True,
        choices=["probe", "short", "pilot", "extended", "formal"],
    )
    parser.add_argument("--devices", default="0")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--arm", choices=ARMS, default="base")
    args = parser.parse_args()
    if args.command == "launch":
        launch(args)
    else:
        if bool(args.adapter) != (args.arm != "base"):
            parser.error("Adapter and arm disagree")
        worker(args)
