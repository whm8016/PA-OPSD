"""Score two completed student solutions using a locked ReasonEval-distilled head."""
import argparse
import json
from pathlib import Path

import torch
from scipy.special import expit
from torch.nn import functional as F

from .human_step_features import Reader, WEIGHT, sha
from .predict_first_error import ROOT, SEEDS, read_json, validate_record


STUDY = ROOT / "outputs/math_tutor_opd/published_teacher_20261213_r1"


def load_head(seed, method):
    folder = STUDY / f"seed_{seed}/formal"
    path = folder / (method + ".pt")
    digest = sha(path)
    lock_path = STUDY / "frozen/lock.json"
    if sha(lock_path) != read_json(STUDY / "scores/summary.json")["locks"][STUDY.name]:
        raise ValueError("head set differs from the scored prediction lock")
    lock = read_json(lock_path)
    receipt = read_json(folder / "receipt.json")
    if digest != lock["models"][str(seed)][method] or digest != receipt["weights"][method]:
        raise ValueError("head does not match the training and evaluation receipts")
    return torch.load(path, map_location="cpu", weights_only=True), digest


@torch.inference_mode()
def score(reader, head, question, steps):
    hidden, raw, _ = reader.steps(question, steps)
    adjustment = F.linear(F.normalize(hidden.float(), dim=1), head["weight"], head["bias"])
    probabilities = expit((raw + adjustment.flatten()).double().numpy())
    position = int(probabilities.argmin())
    return {"score": float(probabilities[position]), "lowest_step": position + 1,
            "continue_probabilities": probabilities.tolist()}


def compare(reader, head, record):
    fields = {"question", "left_steps", "right_steps"}
    if not isinstance(record, dict) or not fields <= record.keys() <= fields | {"id"}:
        raise ValueError("expected question, left_steps, right_steps, and optional id")
    for side in ("left_steps", "right_steps"):
        validate_record({"question": record["question"], "steps": record[side]})
    left = score(reader, head, record["question"], record["left_steps"])
    right = score(reader, head, record["question"], record["right_steps"])
    preferred = "tie"
    if left["score"] > right["score"]:
        preferred = "left"
    elif right["score"] > left["score"]:
        preferred = "right"
    output = {"left": left, "right": right, "preferred": preferred}
    if "id" in record:
        output["id"] = record["id"]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 JSON Lines")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--method", choices=("sft","pair","online","fixed","forward","shuffled"), default="online")
    args = parser.parse_args()
    head, digest = load_head(args.seed, args.method)
    torch.set_num_threads(4)
    reader = Reader(ROOT / ".codex_tmp/skywork_prm_719b56b")
    with args.input.open(encoding="utf-8-sig") as records:
        for line in records:
            if line.strip():
                output = compare(reader, head, json.loads(line))
                output.update(method=args.method, seed=args.seed, head_sha256=digest, backbone_sha256=WEIGHT)
                print(json.dumps(output, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
