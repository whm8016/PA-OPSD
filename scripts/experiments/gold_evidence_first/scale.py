"""Compare 420 and 560 human Gold examples at the same SFT update budget."""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

from scripts import train_pa_opsd_sft as sft
from scripts.pa_opsd_contract import read_jsonl
from scripts.run_pa_opsd_gold import verify_base

ROOT = Path(__file__).resolve().parents[3]
OUTPUTS = ROOT / "outputs/pa_opsd"
UPSTREAM = "ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
ARMS = {"gold420": 420, "gold560": 560}
STEPS = 140
ADAPTER_FILES = (
    "adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "tokenizer_config.json"
)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(output):
    from scripts.experiments.gold_evidence_first import data

    frozen = OUTPUTS / "gold_split_20261120"
    prepared = OUTPUTS / "gold_evidence_first/inputs_v1"
    official = OUTPUTS / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
    original = read_json(frozen / "split_manifest.json")
    phases = read_json(prepared / "manifest.json")
    official_manifest = read_json(official / "manifest.json")
    if (original["sizes"] != {"train": 560, "validation": 140, "test": 300}
            or any(original["split_overlap"].values())
            or phases["source_manifest_sha256"] != digest(frozen / "split_manifest.json")
            or set(official_manifest["ids"]) != set(original["ids"]["validation"])
            or official_manifest["upstream_commit"] != UPSTREAM):
        raise ValueError("Unexpected Gold split or official evaluation protocol")
    sources = data.frozen_rows(frozen, original, "train.jsonl", "train")
    source_rows = {row["sample_id"]: data.training_row(row, data.MEMORY_FIRST) for row in sources}
    groups = {}
    for arm, filename in (("sft", "sft_memory_first.jsonl"), ("stage2", "stage2.jsonl")):
        path = prepared / filename
        rows = read_jsonl(path)
        ids = [row["sample_id"] for row in rows]
        if (digest(path) != phases["files"][filename] or ids != phases["ids"][arm]
                or any(row != source_rows[row["sample_id"]] for row in rows)):
            raise ValueError(f"{arm} differs from the human Gold targets")
        groups[arm] = ids
    if (len(groups["sft"]) != 420 or len(groups["stage2"]) != 140
            or set(groups["sft"]) & set(groups["stage2"])
            or set(groups["sft"] + groups["stage2"]) != set(source_rows)):
        raise ValueError("Unexpected nested Gold training groups")

    output.mkdir(parents=True, exist_ok=False)
    official_files = ("base_model.json", "inputs.jsonl", "gold.jsonl", *(
        name for name in official_manifest["files"] if name.startswith("upstream/")
    ))
    files = {str(Path(__file__).relative_to(ROOT).as_posix()): Path(__file__)}
    for name in ("scripts/pa_opsd_contract.py", "scripts/run_pa_opsd_gold.py", "scripts/train_pa_opsd_sft.py"):
        files[name] = ROOT / name
    for name in official_files:
        path = official / name
        if digest(path) != official_manifest["files"][name]:
            raise ValueError(f"Official bundle hash mismatch for {name}")
        files[f"official/{name}"] = path
    files["official/manifest.json"] = official / "manifest.json"
    for name, source in files.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())

    ids = {"gold420": groups["sft"], "gold560": groups["sft"] + groups["stage2"]}
    counts = {}
    for arm, selected in ids.items():
        rows = [source_rows[key] for key in selected]
        name = f"{arm}.jsonl"
        write_rows(output / name, rows)
        files[name] = output / name
        counts[arm] = dict(Counter(data.assistant_target(row)["diagnosis"] for row in rows))
    write_json(output / "manifest.json", {
        "gold_split_sha256": digest(frozen / "split_manifest.json"),
        "sft_phases_sha256": digest(prepared / "manifest.json"),
        "label_source": "LongTutor human Gold, fixed training split",
        "steps": STEPS,
        "ids": ids,
        "classes": counts,
        "files": {name: digest(path) for name, path in files.items()},
    })


def train(data_path, model, output, steps):
    from transformers import set_seed

    rows = read_jsonl(data_path)
    output.mkdir()
    options = [
        "train", "--data", str(data_path), "--model", str(model), "--lora-r", "8",
        "--assistant-logits-only", "--offload-saved-tensors", "--local-files-only",
        "--output-dir", str(output), "--max-length", "32768", "--batch-size", "1",
        "--gradient-accumulation-steps", "4", "--max-steps", str(steps),
        "--learning-rate", "2e-5", "--seed", "42", "--gradient-checkpointing", "--load-in-4bit",
    ]
    if steps > 1:
        options.extend(("--checkpoint-steps", "20"))
    write_json(output / "argv.json", options)

    def validate(actual, _):
        if actual != rows:
            raise ValueError("Trainer rows differ from verified Gold rows")

    set_seed(42)
    if sft.main(options, validate_manifest=validate):
        raise RuntimeError(f"Training failed for {data_path}")
    summary = read_json(output / "training_summary.json")
    if (summary["optimizer_steps"] != steps or summary["rows"] != len(rows)
            or summary["data_sha256"] != digest(data_path) or summary["init_adapter"] is not None):
        raise ValueError(f"Unexpected training summary for {data_path}")
    write_json(output / "receipt.json", {name: digest(output / name) for name in ADAPTER_FILES})


def check_predictions(path, ids, *, require_valid_smoke=False):
    rows = read_jsonl(path)
    if len(rows) != len(ids) or {row["_key"] for row in rows} != set(ids):
        raise ValueError(f"Official prediction coverage differs for {path}")
    for row in rows:
        reason = row["reason"]
        if not row["diagnosis"] and not (
            reason.startswith("ERROR: RuntimeError: invalid_output_after_retries:")
            or "cannot access local variable 'parsed'" in reason
        ):
            raise ValueError(f"Official prediction infrastructure failure in {path}")
    if require_valid_smoke and not any(row["diagnosis"] for row in rows):
        raise ValueError("Every official smoke reply failed validation; inspect the model service before full inference")


def infer(official, model, output, eval_python, port, *, adapter_paths=None, tests="gold.jsonl",
          require_valid_smoke=False, include_base=False, run_sizes=None, base_only=False):
    manifest = read_json(official / "manifest.json")
    if base_only:
        if adapter_paths or not include_base:
            raise ValueError("Base-only inference requires the base arm alone")
        adapter_paths = {}
    else:
        adapter_paths = adapter_paths or {arm: output / arm for arm in ARMS}
    env = {**os.environ, "OPENAI_API_KEY": "EMPTY", "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1"}
    vllm = eval_python.parent / "vllm"
    adapters = [json.dumps({"name": arm, "path": str(path), "base_model_name": "Qwen2.5-7B-Instruct"})
                for arm, path in adapter_paths.items()]
    command = [
        vllm, "serve", model, "--served-model-name", "Qwen2.5-7B-Instruct", "--host", "127.0.0.1",
        "--port", str(port), "--dtype", "bfloat16", "--max-model-len", "32768",
        "--max-num-seqs", "4", "--gpu-memory-utilization", "0.91",
        "--max-log-len", "48", "--generation-config", "auto",
    ]
    if adapters:
        command.extend(["--enable-lora", "--max-lora-rank", "8", "--max-cpu-loras", "2",
                        "--lora-modules", *adapters])
    write_json(output / "vllm_argv.json", [str(arg) for arg in command])
    log_mode = "ab" if require_valid_smoke else "wb"
    with (output / "vllm.log").open(log_mode) as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            url = env["OPENAI_BASE_URL"] + "/models"
            for _ in range(150):
                if server.poll() is not None:
                    raise RuntimeError("vLLM exited during startup")
                try:
                    with urlopen(url, timeout=3) as response:
                        models = {row["id"]: row for row in json.load(response)["data"]}
                    break
                except OSError:
                    time.sleep(2)
            else:
                raise TimeoutError("vLLM did not start")
            for arm, adapter in adapter_paths.items():
                if (Path(models[arm]["root"]).resolve() != adapter
                        or models[arm]["parent"] != "Qwen2.5-7B-Instruct"):
                    raise ValueError(f"Unexpected vLLM adapter registration for {arm}")
            write_json(output / "models.json", models)
            arms = list(adapter_paths)
            if include_base:
                base_name = "Qwen2.5-7B-Instruct"
                if models[base_name].get("parent") or Path(models[base_name]["root"]).resolve() != model.resolve():
                    raise ValueError("Unexpected vLLM base registration")
                arms.insert(0, base_name)
            for arm in arms:
                arm_dir = output / arm
                arm_dir.mkdir(exist_ok=True)
                for count in run_sizes or (2, len(manifest["ids"])):
                    path = output / arm / f"official_{count}.jsonl"
                    with path.with_suffix(".log").open(log_mode) as inference_log:
                        subprocess.run([
                            eval_python, "-u", "upstream/eval_ai_tutor.py", "--input", "inputs.jsonl",
                            "--tests", tests, "--output", path, "--model", arm,
                            "--temperature", "0", "--max_tokens", "3000", "--workers", "4", "--limit", str(count),
                            *(["--debug"] if base_only else []),
                        ], cwd=official, env=env, stdout=inference_log, stderr=subprocess.STDOUT, check=True)
                    check_predictions(path, manifest["ids"][:count], require_valid_smoke=require_valid_smoke and count == 2)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def verify_runtime(model, official, eval_python):
    expected_vllm = read_json(official / "manifest.json")["vllm_version"]
    actual_vllm = subprocess.check_output(
        [eval_python, "-c", "from importlib.metadata import version; print(version('vllm'))"], text=True
    ).strip()
    if actual_vllm != expected_vllm:
        raise ValueError(f"Pinned vLLM {expected_vllm} is required, found {actual_vllm}")
    verify_base(model, official / "base_model.json")
    pin = read_json(official / "base_model.json")
    if any(digest(model / name) != pin[key] for name, key in (
        ("model.safetensors.index.json", "weight_index_sha256"),
        ("generation_config.json", "generation_config_sha256"),
    )) or any((model / name).exists() for name in ("chat_template.jinja", "chat_template.json", "chat_templates")):
        raise ValueError("Model index, configuration or chat template differs from the pinned base")


def run(bundle, model, eval_python, output, port):
    manifest_path = bundle / "manifest.json"
    manifest = read_json(manifest_path)
    official = bundle / "official"
    if manifest["steps"] != STEPS or any(digest(bundle / name) != wanted for name, wanted in manifest["files"].items()):
        raise ValueError("GPU bundle differs from the verified local package")
    verify_runtime(model, official, eval_python)
    cohorts = {arm: read_jsonl(bundle / f"{arm}.jsonl") for arm in ARMS}
    for arm, rows in cohorts.items():
        if (len(rows) != ARMS[arm] or [row["sample_id"] for row in rows] != manifest["ids"][arm]
                or len(set(manifest["ids"][arm])) != ARMS[arm]):
            raise ValueError(f"Unexpected Gold cohort {arm}")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "environment.json", {
        "manifest_sha256": digest(manifest_path),
        "python": sys.version,
        "packages": {name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                       text=True).strip(),
    })
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                      PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8", TOKENIZERS_PARALLELISM="false")
    tokenizer = sft.load_tokenizer(str(model), local_files_only=True)
    tokenizer.model_max_length = 32768
    longest = sorted(cohorts["gold560"], key=lambda row: len(sft.encode_row(row, tokenizer, 32768)["labels"]),
                     reverse=True)
    smoke = output / "smoke_inputs.jsonl"
    write_rows(smoke, longest[:4])
    for arm in ("smoke", *ARMS):
        path, steps = (smoke, 1) if arm == "smoke" else (bundle / f"{arm}.jsonl", STEPS)
        print(f"Training {arm}: {4 if arm == 'smoke' else ARMS[arm]} distinct examples, {steps} steps", flush=True)
        with (output / f"{arm}.train.log").open("wb") as log:
            subprocess.run([
                sys.executable, "-m", "scripts.experiments.gold_evidence_first.scale", "train-one",
                "--data", path, "--model", model, "--output", output / arm, "--steps", str(steps),
            ], stdout=log, stderr=subprocess.STDOUT, check=True)
    infer(official, model, output, eval_python, port)
    write_json(output / "complete.json", {
        arm: {"predictions": digest(output / arm / "official_140.jsonl"),
              "adapter": read_json(output / arm / "receipt.json")} for arm in ARMS
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("output", type=Path)
    gpu = commands.add_parser("gpu")
    for name in ("bundle", "model", "eval-python", "output"):
        gpu.add_argument(f"--{name}", type=Path, required=True)
    gpu.add_argument("--port", type=int, default=18039)
    train_one = commands.add_parser("train-one", help="Run one isolated training subprocess.")
    for name in ("data", "model", "output"):
        train_one.add_argument(f"--{name}", type=Path, required=True)
    train_one.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output.resolve())
    elif args.command == "train-one":
        if args.steps < 1:
            parser.error("Training steps must be positive")
        train(args.data, args.model, args.output, args.steps)
    else:
        run(args.bundle.resolve(), args.model.resolve(), args.eval_python.absolute(), args.output.resolve(), args.port)


if __name__ == "__main__":
    main()
