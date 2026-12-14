"""Measure a history pointer's effect at the original PA teacher's diagnosis decision."""

import argparse
import json
from collections import Counter
from pathlib import Path

from train import LABELS, codes, read, sha
from v3 import teacher_ids


def inputs(rows, manifest):
    selected = [row for row in rows if row["eligible"]]
    if (len({row["id"] for row in rows}) != len(rows)
            or len(rows) != manifest["total"]
            or Counter(row["gold"] for row in selected) != manifest["eligible_per_label"]):
        raise ValueError("Input panel does not match the frozen manifest")
    return selected


def paired_prompts(tokenizer, row):
    suffix = tokenizer.encode("证据=", add_special_tokens=False)
    suffix += codes(tokenizer, row["rollout_evidence"])
    suffix += tokenizer.encode("\n诊断=", add_special_tokens=False)
    material = row["control_material"]
    if len(tokenizer.encode(material, add_special_tokens=False)) > 768:
        raise ValueError("Original teacher material exceeds its budget")
    marked = dict(row, public=row["public"] + "\n" + row["pointer"])
    return [teacher_ids(tokenizer, item, material) + suffix for item in (row, marked)]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("bundle", "model", "base-pin", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf8"))
    cases = args.bundle / "paired_inputs.jsonl"
    if sha(cases) != manifest["input_sha256"]:
        raise ValueError("Changed input panel")
    rows = inputs(read(cases), manifest)
    if args.smoke:
        rows = [next(r for r in rows if r["gold"] == label) for label in LABELS]
    pin = json.loads(args.base_pin.read_text(encoding="utf8"))
    if pin["base_revision"] != manifest["base_revision"]:
        raise ValueError("Different teacher revision")
    for filename, expected in pin["verified"].items():
        if sha(args.model / filename) != expected:
            raise ValueError(f"Different teacher file: {filename}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True
    ).eval()
    labels = codes(tokenizer, "RCPT")
    with torch.inference_mode(), args.out.open("x", encoding="utf8") as output:
        for row in rows:
            scores = []
            for prompt in paired_prompts(tokenizer, row):
                ids = torch.tensor([prompt], device=model.device)
                logits = model(ids, logits_to_keep=1, use_cache=False).logits[0, -1, labels]
                prob = logits.float().softmax(-1)
                if not torch.isfinite(prob).all():
                    raise ValueError(f"Non-finite probabilities for {row['id']}")
                scores.append(dict(zip(LABELS, prob.tolist())))
            gold = row["gold"]
            record = dict(id=row["id"], gold=gold, control=scores[0], marked=scores[1],
                          delta_gold=scores[1][gold] - scores[0][gold])
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
