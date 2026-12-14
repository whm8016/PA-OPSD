"""Score matched MathTutorBench generations with the pinned upstream reward model implementation."""

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .benchmark import read, write

REVISION = "6faed173ec2bef55cb899b2a3e0f93982f9cb176"
REWARD_REVISION = "b1cf3e323398713e10ed88a4dbfa27f4a8f3b8dc"


def message_key(messages):
    return hashlib.sha256(
        json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf8")
    ).hexdigest()


def verified_scores(folders, official):
    """Reuse only exact official message sequences with two agreeing completed runs."""
    previous = {}
    confirmations = set()
    receipts = {}
    used_predictions = set()
    for folder in dict.fromkeys(p.resolve() for p in folders):
        status_path = folder / "status.json"
        status = read(status_path)
        if (
            status.get("state") != "complete"
            or status.get("reward_revision") != REWARD_REVISION
            or status.get("benchmark_revision") != REVISION
            or status.get("calls_external") != 0
            or status.get("reused_reward_inputs", 0) != 0
        ):
            raise ValueError("expected an independently scored official CPU run")
        receipt = {
            "status_sha256": hashlib.sha256(status_path.read_bytes()).hexdigest(),
            "arms": {},
        }
        local = {}
        predictions = set()
        for arm, source in status["sources"].items():
            path = Path(source["generation_path"])
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != source["response_sha256"]
            ):
                raise ValueError("reused score predictions have changed")
            if (
                hashlib.sha256((path.parent / "config.json").read_bytes()).hexdigest()
                != source["config_sha256"]
            ):
                raise ValueError("reused score generation config has changed")
            if (
                read(path.parent / "config.json")["input_sha256"]
                != status["input_sha256"]
            ):
                raise ValueError("reused score input differs from generation input")
            predictions.add((source["response_sha256"], source["config_sha256"]))
            scored = folder / (arm + ".json")
            receipt["arms"][arm] = hashlib.sha256(scored.read_bytes()).hexdigest()
            for row, score in zip(read(path), read(scored), strict=True):
                if row["group"] != score["group"] or score["win"] != int(
                    score["generated_score"] > score["reference_score"]
                ):
                    raise ValueError("reused score attribution mismatch")
                for response, value in (
                    (row["generated_teacher_utterance"], score["generated_score"]),
                    (row["ground_truth_response"]["text"], score["reference_score"]),
                ):
                    key = message_key(
                        official.PreferenceDataLoader._format_conversation(
                            None, row, response
                        )
                    )
                    if not math.isfinite(value) or (
                        key in local and local[key] != value
                    ):
                        raise ValueError(
                            "inconsistent scores for identical evaluator input"
                        )
                    local[key] = value
        independent = used_predictions.isdisjoint(predictions)
        for key, value in local.items():
            if key in previous:
                if previous[key] != value:
                    raise ValueError("independent reward score mismatch")
                if independent:
                    confirmations.add(key)
            if independent:
                previous[key] = value
        if independent:
            used_predictions.update(predictions)
        receipt["independent_vote"] = independent
        receipts[str(folder)] = receipt
    return {key: previous[key] for key in confirmations}, receipts


def score(args):
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "status.json", {"state": "running"})
    try:
        origin = "reward_model/compute_scaffolding_score.py"
        upstream = args.upstream / origin
        expected = subprocess.check_output(
            ["git", "-C", str(args.repo), "show", REVISION + ":" + origin]
        )
        if expected.replace(b"\r\n", b"\n") != upstream.read_bytes().replace(
            b"\r\n", b"\n"
        ):
            raise ValueError("unexpected official scoring implementation")
        spec = importlib.util.spec_from_file_location("benchmark_pedrm", upstream)
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        if args.model.name != REWARD_REVISION:
            raise ValueError("unexpected reward model revision")
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

        class TensorTemplate:
            def apply_chat_template(self, *args, **kwargs):
                return tok.apply_chat_template(*args, **kwargs, return_dict=False)

        torch.set_num_threads(4)
        rm = SimpleNamespace(
            tokenizer=TensorTemplate(),
            device="cpu",
            model=AutoModelForSequenceClassification.from_pretrained(
                args.model,
                local_files_only=True,
                num_labels=1,
                torch_dtype=torch.bfloat16,
            ).eval(),
        )
        cases = read(args.cases)
        expected_hash = hashlib.sha256(args.cases.read_bytes()).hexdigest()
        sys.path.insert(0, str(args.upstream.resolve()))
        # The pinned package registers its task classes while it imports.
        importlib.import_module("tasks")
        import yaml
        from registry import TaskRegistry
        from tasks.base import TaskConfig

        official_tasks = {}
        for task in sorted({r["task"] for r in cases}):
            importlib.import_module("tasks." + task)
            cfg = yaml.safe_load(
                (args.upstream / "configs" / (task + ".yaml")).read_text(
                    encoding="utf8"
                )
            )
            cfg["dataset_path"] = str(args.upstream / cfg["dataset_path"])
            official_tasks[task] = TaskRegistry.get_task(task)(TaskConfig(**cfg))
        response_cache = {}
        prior, receipts = verified_scores(
            getattr(args, "reuse_official_scores", ()), official
        )
        reused_keys = set()
        spot_checks = 0
        summary = {}
        sources = {}
        for run in args.runs:
            if read(run / "status.json")["state"] != "complete":
                raise ValueError("inference run incomplete")
            config = read(run / "config.json")
            if expected_hash != config["input_sha256"]:
                raise ValueError("inference used different cases")
            for arm in config["arms"]:
                if arm in summary:
                    raise ValueError("duplicate scored arm")
                rows = read(run / (arm + ".json"))
                sources[arm] = {
                    "training_seed": config.get("training_seed"),
                    "generation_path": str((run / (arm + ".json")).resolve()),
                    "response_sha256": hashlib.sha256(
                        (run / (arm + ".json")).read_bytes()
                    ).hexdigest(),
                    "config_sha256": hashlib.sha256(
                        (run / "config.json").read_bytes()
                    ).hexdigest(),
                }
                results = []
                for row, case in zip(rows, cases, strict=True):
                    if any(case[k] != row[k] for k in case):
                        raise ValueError("case metadata or attribution mismatch")
                    scores = []
                    for response in (
                        row["generated_teacher_utterance"],
                        case["ground_truth_response"]["text"],
                    ):
                        key = (case["group"], response)
                        if key not in response_cache:
                            messages = (
                                official.PreferenceDataLoader._format_conversation(
                                    None, case, response
                                )
                            )
                            fingerprint = message_key(messages) if prior else None
                            if fingerprint in prior:
                                response_cache[key] = prior[fingerprint]
                                if (
                                    fingerprint not in reused_keys
                                    and len(reused_keys) % 64 == 0
                                ):
                                    with torch.inference_mode():
                                        repeated = official.RewardModel.get_scores(
                                            rm, [messages]
                                        )[0]
                                    if repeated != prior[fingerprint]:
                                        raise ValueError(
                                            "current CPU reward differs from reused score"
                                        )
                                    spot_checks += 1
                                reused_keys.add(fingerprint)
                            else:
                                with torch.inference_mode():
                                    response_cache[key] = (
                                        official.RewardModel.get_scores(rm, [messages])[
                                            0
                                        ]
                                    )
                        scores.append(response_cache[key])
                    results.append(
                        {
                            "group": case["group"],
                            "task": case["task"],
                            "generated_score": scores[0],
                            "reference_score": scores[1],
                            "win": int(scores[0] > scores[1]),
                            "empty": not row["generated_teacher_utterance"].strip(),
                        }
                    )
                write(args.out / (arm + ".json"), results)
                summary[arm] = {}
                for task in sorted({r["task"] for r in results}):
                    subset = [r for r in results if r["task"] == task]
                    obj = official_tasks[task]
                    predictions = [
                        obj.parse_response(r["generated_teacher_utterance"])
                        for r in rows
                        if r["task"] == task
                    ]
                    question_metric = obj.compute_metrics(
                        predictions, [""] * len(predictions)
                    )["match"]
                    summary[arm][task] = {
                        "upstream_question_match": question_metric,
                        "wins": sum(r["win"] for r in subset),
                        "n": len(subset),
                        "empty": sum(r["empty"] for r in subset),
                    }
                write(args.out / "summary.json", summary)
        write(
            args.out / "status.json",
            {
                "state": "complete",
                "reward_revision": REWARD_REVISION,
                "benchmark_revision": REVISION,
                "input_sha256": expected_hash,
                "calls_external": 0,
                "sources": sources,
                "distinct_rewards": len(response_cache),
                "reused_reward_inputs": len(reused_keys),
                "reused_rewards_recomputed": spot_checks,
                "score_reuse_sources": receipts,
            },
        )
    except BaseException as e:
        write(args.out / "status.json", {"state": "failed", "error": str(e)})
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "upstream", "repo", "cases", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--reuse-official-scores", nargs="+", type=Path, default=[])
    score(p.parse_args())
