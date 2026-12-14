"""Score author-development replies locally using MathTutorBench's released Ped-RM."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .prepare import save

# eth-lre/mathtutorbench 6faed173, reward_model/compute_scaffolding_score.py
SYSTEM_PROMPT = (
    "Judge the pedagogical quality of the responses provided by two teachers. Focus on the quality of the "
    "scaffolding guidance, correctness, and actionability of the feedback through nudges, questions "
    "and hints. Do not give high scores for revealing the full answer."
)


def messages(row, reply):
    history = (
        row["public"]
        .rsplit("\n\n[Dialog History]\n", 1)[1]
        .removesuffix("\n\n[Next tutor response]\n")
        .strip()
    )
    turns = re.split(r"(?m)^(Tutor|Teacher|Student):[ \t]*", history)
    if turns[0] or turns[1] != "Tutor" or turns[-2] != "Student":
        raise ValueError("invalid public dialogue boundaries")
    solution = (
        row["privileged"]
        .rsplit("\n\n[Gold solution to the task]\n", 1)[1]
        .removesuffix("\n\n[Next tutor response]\n")
        .strip()
    )
    start = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Problem: "
            + turns[2].strip()
            + "\nReference Solution: "
            + solution,
        },
    ]
    for role, text in zip(turns[3::2], turns[4::2], strict=True):
        start.append(
            {
                "role": "user" if role == "Student" else "assistant",
                "content": text.strip(),
            }
        )
    return start + [{"role": "assistant", "content": reply}]


def evaluate(cases, runs, model_path, out, provenance=None):
    out.mkdir(parents=True, exist_ok=False)
    save(out / "status.json", {"state": "running"})
    try:
        torch.set_num_threads(4)
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path, local_files_only=True, torch_dtype=torch.bfloat16, num_labels=1
        ).eval()
        cache = {}

        def score(case, reply):
            key = (case["group"], reply)
            if key not in cache:
                ids = tok.apply_chat_template(
                    messages(case, reply),
                    tokenize=True,
                    return_dict=False,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    cache[key] = model(input_ids=ids).logits.item()
            return cache[key]

        summary = {}
        for arm, responses in runs.items():
            by_group = {r["group"]: r for r in responses}
            if len(responses) != len(cases) or set(by_group) != {
                r["group"] for r in cases
            }:
                raise ValueError("incomplete or repeated evaluation groups")
            results = []
            for c in cases:
                r = by_group[c["group"]]
                if r["id"] != c["id"] or r["dataset"] != c["dataset"]:
                    raise ValueError("mismatched reply attribution")
                reference = score(c, c["chosen"])
                generated = score(c, r["reply"])
                results.append(
                    {
                        "group": c["group"],
                        "dataset": c["dataset"],
                        "is_correct": c["is_correct"],
                        "reference_score": reference,
                        "generated_score": generated,
                        "win": int(generated > reference),
                        "empty": not r["reply"].strip(),
                    }
                )
            save(out / (arm + ".json"), results)
            summary[arm] = {"wins": sum(x["win"] for x in results), "n": len(results)}
        save(out / "summary.json", summary)
        save(
            out / "status.json",
            {
                "state": "complete",
                "model": str(model_path),
                "judge_api_calls": 0,
                "sources": provenance or {},
                "benchmark_commit": "6faed173ec2bef55cb899b2a3e0f93982f9cb176",
                "cases": "author development subset, benchmark reward model",
            },
        )
    except BaseException as e:
        save(out / "status.json", {"state": "failed", "error": str(e)})
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--short-run", type=Path)
    p.add_argument("--baseline-run", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    runs = {}
    sources = {}
    cases_sha = hashlib.sha256(args.cases.read_bytes()).hexdigest()
    if args.short_run:
        bound = json.loads((args.short_run / "config.json").read_text())[
            "input_sha256"
        ]["open_dev"]
        if cases_sha != bound:
            raise ValueError("short run references a different case file")
        if (
            json.loads((args.short_run / "status.json").read_text())["state"]
            != "complete"
        ):
            raise ValueError("short run incomplete")
        for path in sorted(args.short_run.glob("*/open_dev.json")):
            arm = "base" if path.parent.name == "warm" else path.parent.name
            runs[arm] = json.loads(path.read_text(encoding="utf-8"))
            cfg = args.short_run / "config.json"
            sources[arm] = {
                "training_seed": json.loads(cfg.read_text())["seed"],
                "generation_path": str(path.resolve()),
                "response_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest(),
            }
    if args.baseline_run:
        bound = json.loads((args.baseline_run / "config.json").read_text())["case_sha"]
        if cases_sha != bound:
            raise ValueError("baseline references a different case file")
        if (
            json.loads((args.baseline_run / "status.json").read_text())["state"]
            != "complete"
        ):
            raise ValueError("8B run incomplete")
        rows = [
            json.loads(line)
            for line in (args.baseline_run / "responses.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        for variant in ("public", "privileged"):
            runs["qwen3_8b_" + variant] = [r for r in rows if r["variant"] == variant]
    if not runs:
        raise ValueError("provide a completed generation run")
    evaluate(cases, runs, args.model, args.out, sources)
