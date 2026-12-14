"""Prepare held-apart project dev prompts and generate matched MathTutorBench readouts."""

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def group(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def use_tutorrl_template(tokenizer, config_path):
    data = config_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != "569355fd6293a40c820487ed3f6b2d532a25ee03399d27e7d5f880968c201406":
        raise ValueError("unexpected TutorRL template file")
    tokenizer.chat_template = json.loads(data)["chat_template"]
    return digest


def check_deployment_template(required_digest, actual_digest):
    if required_digest and required_digest != actual_digest:
        raise ValueError(
            "generation template differs from the native training protocol"
        )


def prepare(args):
    import subprocess

    import yaml

    sys.path.insert(0, str(args.upstream.resolve()))
    # The pinned package registers its task classes while it imports.
    importlib.import_module("tasks")
    from registry import TaskRegistry
    from tasks.base import TaskConfig

    dev = {
        group(json.loads(line)["question"])
        for line in args.dev.read_text(encoding="utf8").splitlines()
    }
    used = {r["problem_sha"] for r in read(args.pilot)["rows"]}
    excluded = {}
    for path in args.exclude_cases:
        used.update(r["group"] for r in read(path))
        excluded[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if min(args.hard_count, args.standard_count) < 0 or not (
        args.hard_count or args.standard_count
    ):
        raise ValueError(
            "benchmark counts must be nonnegative with at least one question"
        )
    for fold in ("warm", "update", "dev", "open_dev"):
        cases = read(args.cases / (fold + ".json"))
        used.update(r["group"] for r in cases)
        if fold == "update":
            used.update(r["donor_group"] for r in cases)
    sample = []
    rev = "6faed173ec2bef55cb899b2a3e0f93982f9cb176"
    for task, count in (
        ("scaffolding_generation_hard", args.hard_count),
        ("scaffolding_generation", args.standard_count),
    ):
        if count == 0:
            continue
        importlib.import_module("tasks." + task)
        config_path = args.upstream / "configs" / (task + ".yaml")
        cfg = yaml.safe_load(config_path.read_text(encoding="utf8"))
        for name in (
            "configs/" + task + ".yaml",
            cfg["dataset_path"],
            "dataloaders/mathbridge.py",
            "tasks/" + task + ".py",
            "tasks/base.py",
        ):
            blob = subprocess.check_output(
                ["git", "-C", str(args.repo), "show", rev + ":" + name]
            )
            if blob.replace(b"\r\n", b"\n") != (
                args.upstream / name
            ).read_bytes().replace(b"\r\n", b"\n"):
                raise ValueError("upstream file revision mismatch: " + name)
        cfg["dataset_path"] = str(args.upstream / cfg["dataset_path"])
        obj = TaskRegistry.get_task(task)(TaskConfig(**cfg))
        eligible = []
        for i, x in enumerate(obj.get_test_examples()):
            key = group(x["question"])
            if (
                key not in dev
                or key in used
                or not x["conversation_json"]
                or x["conversation_json"][-1]["user"] != "Student"
                or x["ground_truth_response"]["user"] not in ("Teacher", "Tutor")
            ):
                continue
            priority = hashlib.sha256(
                ("confirm-20261212-" + task + str(i)).encode()
            ).digest()
            eligible.append((priority, i, key, x))
        taken = 0
        for _, i, key, x in sorted(eligible):
            if key in used:
                continue
            used.add(key)
            sample.append(
                {
                    "task": task,
                    "source_index": i,
                    "group": key,
                    "problem": x["question"],
                    "reference_solution": x["reference_solution"],
                    "dialog_history": x["conversation_json"],
                    "ground_truth_response": x["ground_truth_response"],
                    "system_prompt": obj.get_system_prompt(x),
                    "stop": cfg["stop"],
                }
            )
            taken += 1
            if taken == count:
                break
        if taken != count:
            raise ValueError(f"{task}: only {taken}/{count} eligible")
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "cases.json", sample)
    write(
        args.out / "manifest.json",
        {
            "revision": rev,
            "excluded_case_files": excluded,
            "counts": {
                t: sum(x["task"] == t for x in sample)
                for t in {x["task"] for x in sample}
            },
            "case_sha256": hashlib.sha256(
                (args.out / "cases.json").read_bytes()
            ).hexdigest(),
            "selection": "fixed project development, original pilot and four author splits and donors excluded; Hard then standard, distinct exercise hashes",
        },
    )


def generate(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .train import snapshot

    args.out.mkdir(parents=True, exist_ok=False)
    rows = read(args.input)
    write(args.out / "status.json", {"state": "running"})
    cfg = {
        "model": str(args.model),
        "train": str(args.train),
        "arms": args.arms,
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "max_new_tokens": 2048,
        "temperature": 0,
        "batch_size": args.batch,
        "role": "user",
        "enable_thinking": False,
    }
    write(args.out / "config.json", cfg)
    try:
        if args.batch < 1 or not rows or not args.arms:
            raise ValueError(
                "positive batch size, at least one arm and nonempty cases required"
            )
        if len(set(args.arms)) != len(args.arms) or len(
            {r["group"] for r in rows}
        ) != len(rows):
            raise ValueError("repeated arm or exercise")
        if read(args.train / "status.json")["state"] != "complete":
            raise ValueError("model preparation incomplete")
        if args.released:
            source = read(args.train / "source.json")
            if (
                args.arms != ["tutorrl"]
                or source["repo"] != "eth-nlped/TutorRL-7B"
                or source["revision"] != "db2b934bb6894d801842f24d4dda5ece5a7f1072"
            ):
                raise ValueError("unexpected released model source")
            from .strong_teacher import MANIFEST_SHA, verify_release

            verify_release(args.model, args.train / "manifest.json")
            cfg["release_manifest_sha256"] = MANIFEST_SHA
            cfg["release"] = source
            cfg["training_seed"] = None
        else:
            train_summary = read(args.train / "summary.json")
            verification = read(args.train / "verification.json")
            training_cfg = read(args.train / "config.json")
            if str(args.model) != training_cfg["model"]:
                raise ValueError("base path differs from training")
            cfg["training_seed"] = training_cfg["seed"]
            cfg["training_config_sha256"] = hashlib.sha256(
                (args.train / "config.json").read_bytes()
            ).hexdigest()
            cfg["training_base_sha256"] = verification["base_sha_before_after"]
        cfg["adapter_files"] = {}
        write(args.out / "config.json", cfg)
        tok = AutoTokenizer.from_pretrained(
            args.model, local_files_only=True, padding_side="left"
        )
        if args.tutorrl_template or args.released:
            cfg["tutorrl_template_sha256"] = use_tutorrl_template(
                tok, args.tutorrl_template or args.model / "tokenizer_config.json"
            )
            write(args.out / "config.json", cfg)
        if not args.released:
            check_deployment_template(
                training_cfg.get("deployment_template_sha256"),
                cfg.get("tutorrl_template_sha256"),
            )
        net = (
            AutoModelForCausalLM.from_pretrained(
                args.model, local_files_only=True, torch_dtype=torch.bfloat16
            )
            .to("cuda")
            .eval()
        )
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": x["system_prompt"]}],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            for x in rows
        ]
        for arm in args.arms:
            active = net
            if arm != "base" and not args.released:
                path = args.train / ("warm" if arm == "anchor" else arm) / "adapter"
                active = PeftModel.from_pretrained(net, path, is_trainable=False).eval()
                expected = (
                    {v["start"] for v in train_summary.values() if "start" in v}
                    if arm == "anchor"
                    else {train_summary[arm]["end"]}
                )
                if {snapshot(active, lambda n: ".default." in n)} != expected:
                    raise ValueError(
                        "inference adapter differs from trained arm " + arm
                    )
                cfg["adapter_files"][arm] = hashlib.sha256(
                    (path / "adapter_model.safetensors").read_bytes()
                ).hexdigest()
                write(args.out / "config.json", cfg)
            out = []
            stop = rows[0]["stop"]
            assert all(x["stop"] == stop for x in rows)
            for i in range(0, len(rows), args.batch):
                encoded = tok(
                    prompts[i : i + args.batch],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to("cuda")
                with torch.inference_mode():
                    generation = active.generate(
                        **encoded,
                        do_sample=False,
                        max_new_tokens=2048,
                        stop_strings=stop,
                        tokenizer=tok,
                        pad_token_id=tok.pad_token_id,
                    )
                for x, tokens in zip(
                    rows[i : i + args.batch],
                    generation[:, encoded.input_ids.shape[1] :],
                    strict=True,
                ):
                    ids = tokens.tolist()
                    raw = tok.decode(ids, skip_special_tokens=True)
                    end = min(
                        (raw.index(s) for s in stop if s in raw), default=len(raw)
                    )
                    out.append(
                        {
                            **x,
                            "generated_teacher_utterance": raw[:end],
                            "raw": raw,
                            "generated_token_ids": ids,
                        }
                    )
            if len(out) != len(rows):
                raise ValueError("incomplete benchmark generation")
            write(args.out / (arm + ".json"), out)
            if arm != "base" and not args.released:
                net = active.unload()
        write(args.out / "status.json", {"state": "complete"})
    except BaseException as e:
        write(args.out / "status.json", {"state": "failed", "error": str(e)})
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="op", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--exclude-cases", nargs="*", type=Path, default=[])
    prep.add_argument("--hard-count", type=int, default=20)
    prep.add_argument("--standard-count", type=int, default=40)
    for key in ("upstream", "repo", "pilot", "dev", "cases", "out"):
        prep.add_argument("--" + key, type=Path, required=True)
    gen = sub.add_parser("generate")
    for key in ("model", "train", "input", "out"):
        gen.add_argument("--" + key, type=Path, required=True)
    gen.add_argument("--arms", nargs="+", required=True)
    gen.add_argument("--batch", type=int, default=4)
    gen.add_argument("--released", action="store_true")
    gen.add_argument("--tutorrl-template", type=Path)
    args = p.parse_args()
    (prepare if args.op == "prepare" else generate)(args)
