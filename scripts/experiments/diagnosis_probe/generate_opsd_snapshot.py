"""Generate official LongTutor development predictions from the 420-row snapshot."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from safetensors.torch import load_file
import torch

from scripts.experiments.diagnosis_probe import eval_official_labels as evaluation
from scripts.experiments.diagnosis_probe.train_official_labels import TARGETS
from scripts.experiments.gold_evidence_first import scale
from scripts.experiments.longtutor_reeval import run as archive


def generate(bundle, model, snapshot, order, output):
    bundle, model, snapshot, order, output = (
        path.resolve() for path in (bundle, model, snapshot, order, output)
    )
    state = archive.read_json(snapshot / "receipt.json")
    if (state["batches"], state["rows"]) != (105, 420) or state["updates"] <= 0:
        raise ValueError("Expected the verified batch-105 OPSD snapshot")
    checkpoint_path = snapshot / "checkpoint.pt"
    if archive.digest(checkpoint_path) != state["checkpoint_sha256"]:
        raise ValueError("Snapshot checkpoint hash mismatch")
    torch.set_num_threads(1)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if len(checkpoint["completed"]) != 105 or sum(row["rows"] for row in checkpoint["completed"]) != 420:
        raise ValueError("Checkpoint does not contain the first 420 rows")
    if checkpoint["order"] != archive.read_json(order):
        raise ValueError("Checkpoint does not contain the frozen training order")
    adapter = (snapshot / "adapter").resolve(strict=True)
    config_path = adapter / "adapter_config.json"
    config = archive.read_json(config_path)
    config_hash = archive.digest(config_path)
    if ("adapter_config_sha256" in state and state["adapter_config_sha256"] != config_hash):
        raise ValueError("Snapshot adapter configuration hash mismatch")
    if (config["peft_type"] != "LORA" or config["r"] != 8 or config["lora_alpha"] != 16
            or set(config["target_modules"]) != set(TARGETS) or config["bias"] != "none"
            or any(config.get(key) for key in ("alpha_pattern", "rank_pattern", "use_rslora", "use_dora"))):
        raise ValueError("Unexpected adapter configuration for the frozen training protocol")
    weights = load_file(str(adapter / "adapter_model.safetensors"))
    if weights.keys() != checkpoint["adapter"].keys() or any(
            not torch.equal(weights[key], value) for key, value in checkpoint["adapter"].items()):
        raise ValueError("The exported LoRA differs from the batch-105 checkpoint")
    del checkpoint, weights
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Official evaluation requires PYTHONHASHSEED=0")
    manifest = evaluation.dev_inputs(bundle)
    eval_python = Path(sys.executable)
    scale.verify_runtime(model, bundle, eval_python)
    subprocess.run([sys.executable, "-m", archive.__name__, "check-prompts",
                    "--bundle", str(bundle)], check=True)
    output.mkdir()
    arm = "official_opsd420"
    scale.infer(bundle, model, output, eval_python, 18049,
                adapter_paths={arm: adapter})
    prediction = output / arm / "official_140.jsonl"
    archive.prediction_rows(prediction, manifest["ids"])
    archive.write_json(output / "generation.json", {
        "samples": len(manifest["ids"]), "training_rows": 420,
        "training": archive.digest(snapshot / "receipt.json"),
        "prediction": archive.digest(prediction), "checkpoint": state["checkpoint_sha256"],
        "adapter_config_sha256": config_hash,
        "adapter": archive.digest(adapter / "adapter_model.safetensors"),
        "upstream": evaluation.data.PIN, "inference": manifest["inference"],
        "bundle": evaluation.BUNDLE,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "model", "snapshot", "order", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    generate(**vars(parser.parse_args()))
