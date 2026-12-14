"""Replay the final OPSD adapter on its own 420 public LongTutor inputs."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.experiments.diagnosis_probe import eval_official_labels as ev
from scripts.experiments.diagnosis_probe import official_labels as data
from scripts.experiments.gold_evidence_first import scale
from scripts.experiments.longtutor_reeval import run as archive
from scripts.experiments.opd_evolver.evidence_intervention import (
    STUDENT,
    WEIGHTS,
)

CONFIG = "9dd46aca2639ca9fdbb9b0eaee1fac46ceefbd7d603bfbb6fe5fb2675cb7eeda"
PACKET_SHA256 = "f19ded5411fc6b4bda4a306abecdc41c78509d27e7c84038af43ef41c4925d00"


def check_no_linux_writer(paths):
    if not sys.platform.startswith("linux"):
        return
    targets = {os.fsencode(path.resolve()) for path in paths}
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if cmdline.stat().st_uid != os.getuid():
                continue
            argv = cmdline.read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        if (b"--output" in argv and any(arg.endswith(b"/eval_ai_tutor.py") for arg in argv)
                and argv[argv.index(b"--output") + 1] in targets):
            raise RuntimeError("An existing LongTutor worker still owns this prediction file")


def prepare(bundle, packet):
    manifest = ev.dev_inputs(bundle)
    repro = archive.REPRO.resolve()
    ids = archive.read_json(
        Path("outputs/pa_opsd/gold_evidence_first/inputs_v1/manifest.json")
    )["ids"]["sft"]
    if data.cohort_hash(ids) != data.COHORT or set(ids).intersection(manifest["ids"]):
        raise ValueError("Wrong training split")
    checks = archive.index(
        archive.rows(data.checked(repro / "prompt_checks.jsonl", data.PROMPT_INDEX)),
        "_key",
    )
    positions = {checks[k]["row"] for k in ids}
    histories = data.selected_lines(
        data.checked(repro / "gold_inputs.jsonl", data.HISTORIES), positions
    )
    gold = data.selected_lines(
        data.checked(repro / "upstream" / archive.GOLD_FILE, data.GOLD), positions
    )
    base = archive.index(
        archive.rows(
            data.checked(repro / "autodl_5090_20765/preds.jsonl", data.PREDICTIONS)
        ),
        "_key",
    )
    official = data.upstream_module(repro / "upstream/scripts")
    inputs, queries, annotations = [], [], []
    for key in ids:
        idx = checks[key]["row"]
        sample, annotation = histories[idx], gold[idx]
        query = {
            "_key": key,
            "memory": [{"query": item["query"]} for item in annotation["memory"]],
        }
        messages = official._build_prompts(sample, query)
        fingerprint = hashlib.sha256(
            json.dumps(messages, ensure_ascii=False).encode()
        ).hexdigest()
        if (
            official._sample_key(sample) != key
            or annotation["_key"] != key
            or fingerprint != checks[key]["prompt_sha256"]
            or len(sample["history_info"]) != 199
        ):
            raise ValueError(f"Public prompt mismatch for {key}")
        inputs.append(sample)
        queries.append(query)
        annotations.append(annotation)
    packet.parent.mkdir(parents=True, exist_ok=True)
    if packet.exists():
        raise FileExistsError(packet)
    with TemporaryDirectory(dir=packet.parent) as tmp:
        path = Path(tmp) / "packet"
        path.mkdir()
        shutil.copytree(
            bundle / "upstream",
            path / "upstream",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        shutil.copyfile(bundle / "base_model.json", path / "base_model.json")
        for name, records in (
            ("inputs", inputs),
            ("queries", queries),
            ("gold", annotations),
            ("base", [base[k] for k in ids]),
        ):
            archive.write_rows(path / f"{name}.jsonl", records)
        files = {
            f.relative_to(path).as_posix(): archive.digest(f)
            for f in sorted(
                path.rglob("*"), key=lambda item: item.relative_to(path).as_posix()
            )
            if f.is_file()
        }
        plan = {"ids": ids, "files": files, "vllm_version": manifest["vllm_version"]}
        # Preserve the exact byte representation of the already frozen Windows packet.
        (path / "manifest.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
            encoding="utf8",
            newline="\r\n",
        )
        data.checked(path / "manifest.json", PACKET_SHA256)
        path.rename(packet)


def generate(packet, out, model, adapter, port):
    packet = packet.resolve()
    manifest = archive.read_json(data.checked(packet / "manifest.json", PACKET_SHA256))
    if (
        os.getenv("PYTHONHASHSEED") != "0"
        or data.cohort_hash(manifest["ids"]) != data.COHORT
    ):
        raise ValueError("Unexpected seed or cohort")
    for name, digest in manifest["files"].items():
        data.checked(packet / name, digest)
    for name, digest in data.HASHES.items():
        if name.startswith("upstream/"):
            data.checked(packet / name, digest)
    data.checked(adapter / "adapter_model.safetensors", WEIGHTS)
    data.checked(adapter / "adapter_config.json", CONFIG)
    scale.verify_runtime(model, packet, Path(sys.executable))
    settings = {
        "packet": PACKET_SHA256,
        "adapter": WEIGHTS,
        "public_tests": "queries.jsonl",
        "pythonhashseed": 0,
    }
    pred = out / STUDENT / "official_420.jsonl"
    receipt = out / "generation.json"
    ids = manifest["ids"]
    with archive.lock_output(out):
        check_no_linux_writer((pred, pred.with_name("official_2.jsonl")))
        if not (out / "settings.json").exists() and any(
            p.name != ".run.lock" for p in out.iterdir()
        ):
            raise ValueError("Cannot resume predictions without their settings")
        archive.bind_output(out, "settings.json", settings)
        if receipt.exists():
            expected = {"samples": len(ids), "prediction": archive.digest(pred), "adapter": WEIGHTS}
            if archive.read_json(receipt) != expected:
                raise ValueError("Completed generation no longer matches its receipt")
            scale.check_predictions(pred, ids)
            return
        for path, expected_ids in ((pred.with_name("official_2.jsonl"), ids[:2]), (pred, ids)):
            if path.exists():
                ev.recover_generation(path, expected_ids)
        scale.infer(
            packet, model.resolve(), out.resolve(), Path(sys.executable), port,
            adapter_paths={STUDENT: adapter.resolve()}, tests="queries.jsonl",
            require_valid_smoke=True,
        )
        scale.check_predictions(pred, ids)
        pending = receipt.with_suffix(".tmp")
        archive.write_json(pending, {"samples": len(ids), "prediction": archive.digest(pred), "adapter": WEIGHTS})
        pending.replace(receipt)


def score(packet, bundle, generated, out):
    packet, bundle = packet.resolve(), bundle.resolve()
    plan = archive.read_json(data.checked(packet / "manifest.json", PACKET_SHA256))
    gold = data.checked(packet / "gold.jsonl", plan["files"]["gold.jsonl"])
    base = data.checked(packet / "base.jsonl", plan["files"]["base.jsonl"])
    settings = archive.read_json(generated / "settings.json")
    result = archive.read_json(generated / "generation.json")
    if (
        settings["packet"] != PACKET_SHA256
        or result["samples"] != 420
        or result["adapter"] != WEIGHTS
        or settings["adapter"] != WEIGHTS
    ):
        raise ValueError("Unexpected training-set generation")
    trained = data.checked(
        generated / STUDENT / "official_420.jsonl", result["prediction"]
    )
    annotations = archive.prediction_rows(gold, plan["ids"])
    official = {}
    quality = {}
    for name, pred in (("base", base), (STUDENT, trained)):
        target = out / name
        target.mkdir(parents=True, exist_ok=True)
        ev.score_predictions(
            bundle, pred, target, archive.digest(pred), plan["ids"], gold_path=gold
        )

        scored = archive.prediction_rows(target / "official.metrics.jsonl", plan["ids"])
        if any(
            item["diagnosis_gold"] != annotations[key]["diagnosis"]
            or str(item.get("content_reason")).startswith("worker_error:")
            for key, item in scored.items()
        ):
            raise ValueError(f"Wrong reference or scorer failure in {name}")
        official[name] = scored
        quality[name] = {
            "judge_errors": sum(
                "error" in row for row in archive.rows(target / "judge_calls.jsonl")
            ),
            "content_scored": archive.read_json(target / "official_summary.json")[
                "content"
            ]["scored"],
        }
    archive.write_json(out / "quality.json", quality)
    base_version = archive.read_json(out / "base/judge_version.json")
    trained_version = archive.read_json(out / STUDENT / "judge_version.json")
    if (
        base_version != trained_version
        or base_version["response_model"] != "deepseek-v4-flash"
    ):
        raise ValueError("Training-set judge version mismatch")
    archive.write_rows(
        out / "paired.jsonl",
        (
            {
                "id": key,
                "gold": annotations[key]["diagnosis"],
                **{arm: rows[key]["diagnosis_pred"] for arm, rows in official.items()},
            }
            for key in plan["ids"]
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name, args in (
        ("prepare", ("bundle", "packet")),
        ("generate", ("packet", "out", "model", "adapter")),
        ("score", ("packet", "bundle", "generated", "out")),
    ):
        sub = subs.add_parser(name)
        for arg in args:
            sub.add_argument("--" + arg, type=Path, required=True)
        if name == "generate":
            sub.add_argument("--port", type=int, default=18049)
    kwargs = vars(parser.parse_args())
    {"prepare": prepare, "generate": generate, "score": score}[kwargs.pop("command")](
        **kwargs
    )
