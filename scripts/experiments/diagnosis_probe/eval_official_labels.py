"""Evaluate the diagnosis adapter by generating full LongTutor replies on frozen dev140."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from threading import Lock

from scripts.experiments.diagnosis_probe import official_labels as data
from scripts.experiments.diagnosis_probe.train_official_labels import (
    check_base_directory,
)
from scripts.experiments.gold_evidence_first import scale
from scripts.experiments.longtutor_reeval import run as archive

BUNDLE = "4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861"
ARM = "diagnosis_only"


def dev_inputs(folder):
    data.checked(folder / "manifest.json", BUNDLE)
    m = archive.read_json(folder / "manifest.json")
    for name in ("gold.jsonl", "inputs.jsonl", "base.jsonl", "base_model.json"):
        data.checked(folder / name, m["files"][name])
    for name in m["files"]:
        if name.startswith("upstream/"):
            data.checked(folder / name, m["files"][name])
    return m


def recover_generation(path, ids):
    archive.recover_prediction_tail(path)
    rows = archive.prediction_rows(path, ids, complete=False)
    failed = {key for key, row in rows.items() if archive.inference_failure(row)}
    if not failed:
        return
    # The official resume loop skips every ID already present, even a failed API request.
    # Keep a byte-for-byte copy and let that loop regenerate only service failures.
    raw = path.read_bytes()
    saved = path.with_suffix("." + hashlib.sha256(raw).hexdigest() + ".service-failure.jsonl")
    pending = path.with_suffix(".recovering")
    if not saved.exists():
        pending.write_bytes(raw)
        pending.replace(saved)
    elif saved.read_bytes() != raw:
        raise ValueError("Recovery archive differs from the interrupted output")
    kept = [
        line
        for line in raw.splitlines(keepends=True)
        if line.strip() and json.loads(line)["_key"] not in failed
    ]
    pending.write_bytes(b"".join(kept))
    pending.replace(path)


def infer(bundle, train_run, model_dir, eval_python, out, port):
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Launch with PYTHONHASHSEED=0")
    bundle, train_run, model_dir, out = (p.resolve() for p in (bundle, train_run, model_dir, out))
    m = dev_inputs(bundle)
    r = archive.read_json(train_run / "receipt.json")
    c = r["config"]
    if c["smoke"] or c["rows"] != 420 or c["expected_steps"] != 105 or c["base_pin"] != data.BASE_PIN:
        raise ValueError("Expected a completed full 420-example diagnosis run")
    for name, h in r["files"].items():
        data.checked(train_run / name, h)
    check_base_directory(model_dir)
    scale.verify_runtime(model_dir, bundle, eval_python)
    # Check prompt hashes against the reproduced base in the actual inference interpreter.
    subprocess.run(
        [str(eval_python), "-m", archive.__name__, "check-prompts", "--bundle", str(bundle)], check=True
    )
    binding = {
        "model": ARM,
        "training": archive.digest(train_run / "receipt.json"),
        "adapter": r["files"]["adapter/adapter_model.safetensors"],
        "bundle": BUNDLE,
        "vllm": m["vllm_version"],
        "upstream": data.PIN,
        "inference": m["inference"],
        "samples": len(m["ids"]),
        "base_predictions": m["files"]["base.jsonl"],
    }
    with archive.lock_output(out):
        if not (out / "start.json").exists() and (out / ARM).exists():
            raise ValueError("Existing predictions have no settings binding")
        archive.bind_output(out, "start.json", binding)
        pred = out / ARM / "official_140.jsonl"
        if (out / "generation.json").exists():
            receipt = archive.read_json(out / "generation.json")
            if receipt != {**binding, "prediction": archive.digest(pred)}:
                raise ValueError("Completed generation changed")
            return
        for n in (2, 140):
            path = out / ARM / f"official_{n}.jsonl"
            if path.exists():
                recover_generation(path, m["ids"][:n])
        scale.infer(
            bundle,
            model_dir,
            out,
            eval_python,
            port,
            adapter_paths={ARM: train_run / "adapter"},
            require_valid_smoke=True,
        )
        archive.prediction_rows(pred, m["ids"])
        archive.write_json(out / "generation.json", {**binding, "prediction": archive.digest(pred)})


def score(bundle, generation, out):
    bundle = bundle.resolve()
    m = dev_inputs(bundle)
    receipt = archive.read_json(generation / "generation.json")
    if receipt["bundle"] != BUNDLE or receipt["model"] != ARM or receipt["samples"] != len(m["ids"]):
        raise ValueError("Generation protocol differs from the comparison")
    pred = data.checked(generation / ARM / "official_140.jsonl", receipt["prediction"])
    score_predictions(bundle, pred, out, archive.digest(generation / "generation.json"), m["ids"])


JUDGE_PROFILES = {
    "deepseek": ("https://api.deepseek.com", "deepseek-flash", "DEEPSEEK_API_KEY", "deepseek-eval.dpapi"),
    "wozaixue": ("https://llm.wozaixue.com/v1", "deepseek-v4-1-flash-261017", "OPSD_EVAL_API_KEY", "wozaixue-eval.dpapi"),
}
JUDGE_URL, JUDGE_MODEL, JUDGE_KEY_ENV, JUDGE_KEY_FILE = JUDGE_PROFILES[
    os.environ.get("OPSD_EVAL_PROVIDER", "deepseek")
]


def score_base(bundle, out):
    bundle = bundle.resolve()
    manifest = dev_inputs(bundle)
    pred = bundle / "base.jsonl"
    score_predictions(bundle, pred, out, archive.digest(pred), manifest["ids"])


def judge_key():
    if os.environ.get(JUDGE_KEY_ENV):
        return os.environ[JUDGE_KEY_ENV]
    if os.name != "nt":
        raise RuntimeError(f"Set {JUDGE_KEY_ENV} for the local judge process")
    script = (
        "$ErrorActionPreference='Stop'; "
        f"$p=Join-Path $env:LOCALAPPDATA 'OPSD/credentials/{JUDGE_KEY_FILE}'; "
        "$s=ConvertTo-SecureString ([IO.File]::ReadAllText($p)); "
        "[Console]::Write(([Net.NetworkCredential]::new('',$s)).Password)"
    )
    shell = shutil.which("pwsh") or "powershell.exe"
    return subprocess.check_output(
        [shell, "-NoProfile", "-NonInteractive", "-Command", script], text=True
    ).strip()


def score_predictions(bundle, pred, out, generation_hash, ids, *, gold_path=None):
    from openai import OpenAI

    from scripts.experiments.gold_evidence_first.scale_judge import (
        score as official_score,
    )

    m = dev_inputs(bundle)
    values = archive.prediction_rows(pred, ids)
    if any(archive.inference_failure(r) for r in values.values()):
        raise ValueError("Incomplete model service generation")
    grader = archive.scorer_module(bundle)
    with archive.lock_output(out), OpenAI(base_url=JUDGE_URL, api_key=judge_key(), max_retries=0) as client:
        metrics = out / "official.metrics.jsonl"
        settings = out / "settings.json"
        if metrics.exists() and not settings.exists():
            raise ValueError("Existing scoring output is not bound to these predictions")
        archive.bind_output(
            out,
            settings.name,
            {
                "generation": generation_hash,
                "pred": archive.digest(pred),
                "gold": archive.digest(gold_path or (bundle / "gold.jsonl")),
                "bundle": BUNDLE,
                "model": JUDGE_MODEL,
                "base_url": JUDGE_URL,
                "temperature": 0,
                "scorer": m["files"]["upstream/compute_ai_tutor_eval_metrics.py"],
            },
        )
        if metrics.exists():
            archive.recover_prediction_tail(metrics)
            archive.prediction_rows(metrics, ids, complete=False)
        # The same requested alias can resolve differently across deployments.
        create = client.chat.completions.create
        lock = Lock()

        calls_path = out / "judge_calls.jsonl"
        if calls_path.exists():
            archive.recover_prediction_tail(calls_path)
        if (metrics.exists() and (not calls_path.exists() or not calls_path.stat().st_size)
                and any(values[k]["content"].strip() for k in archive.prediction_rows(metrics, ids, complete=False))):
            raise ValueError("Cached teaching grades lack their judge response log")

        def metered(**kwargs):
            response = create(**kwargs)
            event = {
                "response_id": response.id,
                "model": response.model,
                "usage": response.usage.model_dump() if response.usage else None,
            }
            with lock, calls_path.open("a", encoding="utf-8") as log:
                print(json.dumps(event), file=log)
            return response

        client.chat.completions.create = metered
        result = official_score(grader, client, pred, bundle, metrics, JUDGE_MODEL, gold_path=gold_path, count=len(ids))
        archive.prediction_rows(metrics, ids)
        if result["samples"] != len(ids) or result["missing_gold"]:
            raise ValueError("Official scorer did not cover every paired development example")
        versions = {r["model"] for r in archive.rows(calls_path)} if calls_path.exists() else set()
        if ((not versions and any(row["content"].strip() for row in values.values()))
                or len(versions) > 1 or not all(versions)):
            raise ValueError("Missing or mixed judge response model IDs")
        archive.write_json(out / "judge_version.json", {"response_model": next(iter(versions), None)})
        archive.write_json(out / "official_summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command, names in (("infer", ("train-run", "model-dir", "eval-python")), ("score", ("generation",)), ("score-base", ())):
        p = sub.add_parser(command)
        for n in ("bundle", "out", *names):
            p.add_argument("--" + n, type=Path, required=True)
        if command == "infer":
            p.add_argument("--port", type=int, default=18049)
    args = vars(parser.parse_args())
    {"infer": infer, "score": score, "score-base": score_base}[args.pop("command")](**args)
