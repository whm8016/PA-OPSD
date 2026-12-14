"""Stop at the first public solution step for which a locked policy recommends a reminder."""
import argparse
import json
from pathlib import Path

import torch
from scipy.special import expit
from torch.nn import functional as F

from .human_step_features import Reader, sha
from .predict_first_error import ROOT, SEEDS, read_json, validate_record
from .stream_step_features import stream_steps


TEST = ROOT / "outputs/math_tutor_opd/prmbench_timing_20261213_r1"


def load_policy(method, seed, operating_point):
    lock_path = TEST / "frozen/lock.json"
    lock = read_json(lock_path)
    if sha(lock_path) != read_json(TEST / "scores/summary.json")["lock"]:
        raise ValueError("prediction lock differs from the scored version")
    if method not in lock["methods"]:
        raise ValueError("unrecognized method")
    threshold = lock["thresholds"][operating_point][method]
    if method == "raw":
        return None, threshold
    if method == "start":
        run, arm = "verified_timing_20261213_r1", "sft"
    elif method.startswith("replay_"):
        run, arm = "replay_timing_20261213_r1", method.removeprefix("replay_")
    else:
        run, arm = "published_teacher_20261213_r1", method
    file = TEST.parent / run / f"seed_{seed}/formal" / (arm+".pt")
    if sha(file) != lock["weights"][str(seed)][method]:
        raise ValueError("policy differs from its frozen snapshot")
    return torch.load(file, weights_only=True, map_location="cpu"), threshold


@torch.inference_mode()
def first_reminder(reader, question, arriving_steps, head, threshold):
    observed = []
    probabilities = []
    stopped = 0
    for step in arriving_steps:
        observed.append(step)
        hidden, _ = stream_steps(reader, question, observed)
        z = F.linear(hidden[-1:],reader.w,reader.b).squeeze()
        if head is not None:
            z = z + F.linear(F.normalize(hidden[-1:],dim=1),head["weight"],head["bias"]).squeeze()
        p = float(expit(z.double().item()))
        probabilities.append(p)
        if p < threshold:
            stopped = len(observed)
            break
    return dict(first_reminder=stopped, step_text=observed[-1] if stopped else None,
                observed_steps=len(observed),continue_probabilities=probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="UTF-8 JSON Lines containing question and steps")
    parser.add_argument("--method", default="online", help="method name from the joint prediction lock")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--operating-point", choices=("fixed","matched"), default="fixed")
    args = parser.parse_args()
    head, threshold = load_policy(args.method, args.seed, args.operating_point)
    torch.set_num_threads(4)
    reader = Reader(ROOT / ".codex_tmp/skywork_prm_719b56b")
    with args.input.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            question, steps = validate_record(record)
            result = first_reminder(reader, question, iter(steps), head, threshold)
            if "id" in record:
                result["id"] = record["id"]
            result.update(method=args.method, seed=args.seed, threshold=threshold)
            print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
