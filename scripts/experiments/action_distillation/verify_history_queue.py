"""Validate training receipts and all three public prediction files before poweroff."""

import argparse
import json
import math
import re
from pathlib import Path

if __package__:
    from .provenance import digest
else:
    from provenance import digest

ARMS = ("solution", "statistics", "records")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def trained(bundle, dest, arm, count):
    receipt = read(dest / "receipt.json")
    cfg = read(bundle / "protocol.json")
    base_start = cfg.get("student_start") == "base"
    seed = (
        None
        if base_start
        else digest(bundle.parent / "seed_adapter/adapter_model.safetensors")
    )
    expected = {
        "arm": "pa",
        "material": arm,
        "teacher_mode": "fixed",
        "initial": seed,
        "teacher_snapshot_adapter_sha256": seed,
        "examples": count,
        "updates": count // 2,
        "limit": 72,
        "input_hash": cfg["sha256"]["train"],
        "materials_sha256": digest(bundle / "materials.jsonl"),
        "code": digest(Path(__file__).with_name("v3.py")),
        "shared": digest(Path(__file__).with_name("train.py")),
        "final": digest(dest / "adapter/adapter_model.safetensors"),
    }
    if base_start:
        expected.update(
            {
                "student_start": "base",
                "teacher_policy": "base",
                "base_verification_sha256": digest(bundle / "base_verification.json"),
            }
        )
        fresh = receipt.get("fresh_lora_sha256")
        if (
            not isinstance(fresh, str)
            or not re.fullmatch(r"[0-9a-f]{64}", fresh)
            or receipt["team"] is not None
        ):
            raise ValueError("Missing fresh base initialization proof")
    if (
        any(receipt.get(k) != v for k, v in expected.items())
        or receipt["final"] == seed
    ):
        raise ValueError(f"Incorrect training receipt for {dest}")
    steps = rows(dest / "steps.jsonl")
    if [s["id"] for s in steps] != cfg["train_ids"][:count] or not all(
        math.isfinite(s["loss"]) for s in steps
    ):
        raise ValueError(f"Incomplete training steps in {dest}")


def predictions(bundle, out):
    ids = [r["id"] for r in rows(bundle / "dev.jsonl")]
    if len(set(ids)) != 140 or len(ids) != 140:
        raise ValueError("Invalid development panel")
    fresh_hashes = set()
    for arm in ARMS:
        trained(bundle, bundle / arm, arm, 72)
        trained(bundle, bundle.parent / "smoke" / arm, arm, 4)
        file = out / (arm + ".jsonl")
        proof = read(out / (arm + ".proof.json"))
        fresh_hashes.update(
            read(r / arm / "receipt.json").get("fresh_lora_sha256")
            for r in (bundle, bundle.parent / "smoke")
        )
        prediction = rows(file)
        if (
            proof["structured_sha256"] != digest(file)
            or proof["start"]["dev"] != digest(bundle / "dev.jsonl")
            or proof["start"]["adapter"] != read(bundle / arm / "receipt.json")["final"]
            or [r["id"] for r in prediction] != ids
            or any(
                r["model"] != arm
                or r["diagnosis"] not in tuple("RCPT")
                or r["action"] not in tuple("ABCDEFGH")
                for r in prediction
            )
        ):
            raise ValueError(f"Incomplete or mismatched predictions for {arm}")
    if len(fresh_hashes) != 1:
        raise ValueError("The arms did not start from identical student adapters")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--train", choices=ARMS)
    p.add_argument("--count", type=int, choices=(4, 72))
    a = p.parse_args()
    if a.train:
        trained(a.bundle, a.dest, a.train, a.count)
    else:
        predictions(a.bundle, a.dest)
