"""Resume the official 800/200 inference after an instance interruption."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from scripts.experiments.gold_evidence_first import repartition, scale


def resumable_lines(path, ids):
    """Keep complete official outputs byte-for-byte and retry infrastructure failures."""
    allowed = set(ids)
    raw_lines = path.read_bytes().splitlines(keepends=True)
    retained, seen = [], set()
    for i, line in enumerate(raw_lines):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if i == len(raw_lines) - 1 and not line.endswith(b"\n"):
                continue
            raise
        key = row["_key"]
        if key not in allowed or key in seen:
            raise ValueError(f"Unexpected or duplicate official inference key in {path}")
        seen.add(key)
        if (not row["diagnosis"] and row["reason"].startswith("ERROR:")
                and not row["reason"].startswith("ERROR: RuntimeError: invalid_output_after_retries:")
                and "cannot access local variable 'parsed'" not in row["reason"]):
            continue
        retained.append(line if line.endswith(b"\n") else line + b"\n")
    return b"".join(retained)


def run(bundle, model, eval_python, output, port):
    manifest = scale.read_json(bundle / "manifest.json")
    if any(scale.digest(bundle / name) != expected for name, expected in manifest["files"].items()):
        raise ValueError("The original GPU bundle differs from its manifest")
    official = bundle / "official"
    ids = manifest["blind_ids"]
    if (len(set(ids)) != repartition.BLIND_SIZE or set(ids) & set(manifest["training_ids"])
            or scale.read_json(official / "manifest.json")["ids"] != ids):
        raise ValueError("Invalid frozen blind cohort")
    adapters = {"gold420": bundle / "adapters/gold420", "gold800": output / "gold800"}
    trained = adapters["gold800"]
    summary = scale.read_json(trained / "training_summary.json")
    if (summary["optimizer_steps"] != repartition.STEPS or summary["rows"] != repartition.TRAIN_SIZE
            or summary["init_adapter"] is not None
            or summary["data_sha256"] != manifest["files"]["gold800.jsonl"]):
        raise ValueError("No complete matching 800-row checkpoint is available")
    receipt = scale.read_json(trained / "receipt.json")
    if any(scale.digest(trained / name) != receipt[name] for name in scale.ADAPTER_FILES):
        raise ValueError("The 800-row checkpoint differs from the saved receipt")
    scale.verify_runtime(model, official, eval_python)

    interrupted = Path(tempfile.mkdtemp(prefix="before_resume_", dir=output))
    for path in (output / "vllm.log", *(output / arm / f"official_{count}.{suffix}"
                                      for arm in adapters
                                      for count in (2, len(ids))
                                      for suffix in ("log", "jsonl"))):
        if not path.is_file():
            continue
        saved = interrupted / path.relative_to(output)
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, saved)
        if path.suffix == ".jsonl":
            cohort = ids[:2] if path.stem == "official_2" else ids
            valid = resumable_lines(saved, cohort)
            if valid != saved.read_bytes():
                staged = path.with_suffix(".tmp")
                staged.write_bytes(valid)
                staged.replace(path)
    scale.infer(official, model, output, eval_python, port, adapter_paths=adapters, tests="tests.jsonl")
    scale.write_json(output / "complete.json", {
        "bundle": scale.digest(bundle / "manifest.json"),
        "arms": {arm: {
            "predictions": scale.digest(output / arm / f"official_{len(ids)}.jsonl"),
            "adapter": {name: scale.digest(adapters[arm] / name)
                        for name in ("adapter_config.json", "adapter_model.safetensors")},
        } for arm in adapters},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "model", "eval-python", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18039)
    args = parser.parse_args()
    run(args.bundle.resolve(), args.model.resolve(), args.eval_python.absolute(), args.output.resolve(), args.port)
