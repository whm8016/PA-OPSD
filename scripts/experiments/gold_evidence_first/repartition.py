"""Train on 800 approved Gold examples and compare with the archived 420 adapter."""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from scripts import train_pa_opsd_sft as sft
from scripts.pa_opsd_contract import read_jsonl

from . import scale

ROOT = scale.ROOT
OUTPUT = scale.OUTPUTS / "gold_sft_800_200_20261129"
TRAIN_SIZE, BLIND_SIZE, STEPS = 800, 200, 200
ARMS = ("gold420", "gold800")


def promote_groups(metadata, count):
    """Select whole groups with a fixed, label-independent order."""
    from scripts.build_pa_opsd_gold_split import components

    groups = components(metadata)
    random.Random(42).shuffle(groups)
    chosen = {0: ()}
    for index, group in enumerate(groups):
        for total, selections in list(chosen.items()):
            new_total = total + len(group)
            if new_total <= count and new_total not in chosen:
                chosen[new_total] = selections + (index,)
        if count in chosen:
            return {item["sample_id"] for selected in chosen[count] for item in groups[selected]}
    raise ValueError(f"Could not place exactly {count} scenarios without splitting groups")


def prepare(output):
    from scripts.build_pa_opsd_gold_split import training_row
    from scripts.experiments.gold_evidence_first import data
    from scripts.experiments.longtutor_reeval import run as protocol

    frozen = scale.OUTPUTS / "gold_split_20261120"
    old = scale.OUTPUTS / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123"
    anchor = scale.OUTPUTS / "gold_evidence_first/opd_variants/anchor"
    repro = ROOT / "outputs/longtutor_b1/official_ba40af3"
    manifest_path = frozen / "split_manifest.json"
    manifest = scale.read_json(manifest_path)
    original = protocol.verify_bundle(old / "bundle")
    pinned = scale.read_json(repro / "preflight.json")
    originals = data.frozen_rows(frozen, manifest, "train.jsonl", "train")
    development = data.frozen_rows(frozen, manifest, "prompts.jsonl", "validation")
    sealed_path = frozen / "sealed/prompts.jsonl"
    sealed = read_jsonl(sealed_path)
    if (manifest["sizes"] != {"train": 560, "validation": 140, "test": 300}
            or any(manifest["split_overlap"].values())
            or scale.digest(sealed_path) != manifest["files"]["sealed/prompts.jsonl"]
            or [row["sample_id"] for row in sealed] != manifest["ids"]["test"]):
        raise ValueError("Unexpected original Gold split")
    metadata = [{"sample_id": row["sample_id"], **data.group_metadata(row)} for row in sealed]
    promote = promote_groups(metadata, 100)
    promoted = [row for row in sealed if row["sample_id"] in promote]
    blind = [row for row in sealed if row["sample_id"] not in promote]
    holdout = [row["sample_id"] for row in blind]
    overlaps = data.overlaps(originals + development + promoted, blind)
    if len(holdout) != BLIND_SIZE or any(overlaps.values()):
        raise ValueError("New blind set overlaps the Gold training scenarios")

    annotations = repro / "upstream" / protocol.GOLD_FILE
    histories = repro / "gold_inputs.jsonl"
    if (pinned["upstream_commit"] != scale.UPSTREAM or original["upstream_commit"] != scale.UPSTREAM
            or scale.digest(annotations) != pinned["gold_annotations_sha256"]
            or scale.digest(histories) != pinned["gold_input_sha256"]):
        raise ValueError("Pinned upstream Gold input or reference hash differs")
    gold = protocol.index(read_jsonl(annotations), "_key")
    if set(gold) != {key for ids in manifest["ids"].values() for key in ids}:
        raise ValueError("Source annotations differ from the official 1,000 Gold scenarios")
    targets = []
    for row in development + promoted:
        annotation = gold[row["sample_id"]]
        target = {name: annotation[name] for name in ("diagnosis", "reason", "strategy", "content")}
        target["memory"] = [{"id": f"Q{i}", "answer": item["answer"]}
                            for i, item in enumerate(annotation["memory"], 1)]
        targets.append(training_row({**row, "target": target}))
    train = [data.training_row(row, data.MEMORY_FIRST) for row in originals + targets]
    train_ids = [row["sample_id"] for row in train]
    if len(train_ids) != TRAIN_SIZE or len(set(train_ids)) != TRAIN_SIZE or set(train_ids) & set(holdout):
        raise ValueError("Incorrect 800/200 train and blind mapping")
    previous = scale.read_json(anchor / "run_receipt.json")
    bundle_420 = scale.OUTPUTS / "gold_evidence_first/inputs_v1"
    frozen_420 = read_jsonl(bundle_420 / "sft_memory_first.jsonl")
    training_by_id = {row["sample_id"]: row for row in train}
    if (previous["arm"] != "memory_first" or previous["rows"] != 420 or previous["effective_steps"] != 105
            or scale.digest(bundle_420 / "sft_memory_first.jsonl") != previous["data_sha256"]
            or len(frozen_420) != 420 or any(training_by_id[row["sample_id"]] != row for row in frozen_420)):
        raise ValueError("The archived 420 checkpoint does not match the intended baseline")

    output.mkdir(parents=True, exist_ok=False)
    bundle = output / "bundle"
    sources = {str(path.relative_to(ROOT).as_posix()): path
               for path in (Path(__file__), Path(scale.__file__))}
    for name in ("scripts/pa_opsd_contract.py", "scripts/run_pa_opsd_gold.py", "scripts/train_pa_opsd_sft.py"):
        sources[name] = ROOT / name
    official = bundle / "official"
    for name in ("base_model.json", *(file for file in original["files"] if file.startswith("upstream/"))):
        sources[f"official/{name}"] = old / "bundle" / name
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        source = anchor / name
        if (scale.digest(source) != previous["adapter"][name]
                or scale.digest(source) != original["files"][f"adapters/memory_first/{name}"]):
            raise ValueError(f"Archived 420 adapter file changed: {name}")
        sources[f"adapters/gold420/{name}"] = source
    for name, source in sources.items():
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
    shutil.copyfile(anchor / "run_receipt.json", output / "gold420_run_receipt.json")
    upstream = protocol.load_upstream(old / "bundle")
    aligned = protocol.index(
        (dict(row, _key=key) for row in read_jsonl(histories) if (key := upstream._sample_key(row)) in holdout),
        "_key",
    )
    if set(aligned) != set(holdout):
        raise ValueError("Blind Gold histories cannot be aligned")
    queries = {key: {"_key": key, "memory": [{"query": item["query"]} for item in gold[key]["memory"]]}
               for key in holdout}
    prompt_hashes = {}
    for key in holdout:
        prompts = upstream._build_prompts(aligned[key], queries[key])
        if prompts != upstream._build_prompts(aligned[key], gold[key]):
            raise ValueError("Query-only bundle changes an official prompt")
        prompt_hashes[key] = sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest()
    scale.write_rows(official / "inputs.jsonl", (aligned[key] for key in holdout))
    scale.write_rows(official / "tests.jsonl", (queries[key] for key in holdout))
    scale.write_rows(output / "blind_gold.jsonl", (gold[key] for key in holdout))
    scale.write_json(official / "manifest.json", {
        "ids": holdout, "prompt_sha256": prompt_hashes, "upstream_commit": scale.UPSTREAM,
        "base_revision": original["base_revision"], "vllm_version": original["vllm_version"],
    })
    scale.write_rows(bundle / "gold800.jsonl", train)
    files = {path.relative_to(bundle).as_posix(): scale.digest(path) for path in bundle.rglob("*") if path.is_file()}
    scale.write_json(bundle / "manifest.json", {
        "original_split_sha256": scale.digest(manifest_path), "overlaps": overlaps,
        "training_counts": {"old_train": 560, "old_development": 140, "promoted": 100},
        "training_diagnoses": dict(Counter(data.assistant_target(row)["diagnosis"] for row in train)),
        "training_ids": train_ids, "baseline_training_ids": [row["sample_id"] for row in frozen_420],
        "blind_ids": holdout, "blind_gold_sha256": scale.digest(output / "blind_gold.jsonl"),
        "steps": STEPS, "files": files,
    })


def gpu(bundle, model, eval_python, output, port):
    manifest_path = bundle / "manifest.json"
    manifest = scale.read_json(manifest_path)
    if any(scale.digest(bundle / name) != expected for name, expected in manifest["files"].items()):
        raise ValueError("Distributed bundle hashes differ")
    official = bundle / "official"
    rows = read_jsonl(bundle / "gold800.jsonl")
    keys = [row["sample_id"] for row in rows]
    if (len(set(keys)) != TRAIN_SIZE or keys != manifest["training_ids"] or manifest["steps"] != STEPS
            or len(set(manifest["blind_ids"])) != BLIND_SIZE or set(keys) & set(manifest["blind_ids"])
            or scale.read_json(official / "manifest.json")["ids"] != manifest["blind_ids"]):
        raise ValueError("Invalid approved train and blind split")
    scale.verify_runtime(model, official, eval_python)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                      PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false")
    output.mkdir(parents=True, exist_ok=False)
    tokenizer = sft.load_tokenizer(str(model), local_files_only=True)
    tokenizer.model_max_length = 32768
    longest = sorted(rows, key=lambda row: len(sft.encode_row(row, tokenizer, 32768)["labels"]), reverse=True)
    smoke = output / "smoke_inputs.jsonl"
    scale.write_rows(smoke, longest[:4])
    for arm, path, steps in (("smoke", smoke, 1), ("gold800", bundle / "gold800.jsonl", STEPS)):
        print(f"Training {arm} for {steps} updates", flush=True)
        with (output / f"{arm}.train.log").open("wb") as log:
            subprocess.run([
                sys.executable, "-m", "scripts.experiments.gold_evidence_first.scale", "train-one",
                "--data", path, "--model", model, "--output", output / arm, "--steps", str(steps),
            ], stdout=log, stderr=subprocess.STDOUT, check=True)
    adapters = {"gold420": bundle / "adapters/gold420", "gold800": output / "gold800"}
    scale.infer(official, model, output, eval_python, port, adapter_paths=adapters, tests="tests.jsonl")
    scale.write_json(output / "complete.json", {
        "bundle": scale.digest(manifest_path),
        "arms": {arm: {
            "predictions": scale.digest(output / arm / f"official_{BLIND_SIZE}.jsonl"),
            "adapter": {name: scale.digest(adapters[arm] / name)
                        for name in ("adapter_config.json", "adapter_model.safetensors")},
        } for arm in ARMS},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("output", type=Path)
    run = commands.add_parser("gpu")
    for name in ("bundle", "model", "eval-python", "output"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--port", type=int, default=18039)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output.resolve())
    else:
        gpu(args.bundle.resolve(), args.model.resolve(), args.eval_python.absolute(), args.output.resolve(), args.port)


if __name__ == "__main__":
    main()
