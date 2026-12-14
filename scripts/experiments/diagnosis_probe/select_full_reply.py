"""Select one unmodified archived tutor reply using only deployment-visible evidence."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.experiments.diagnosis_probe.fit_adapter_gate import fit
from scripts.experiments.diagnosis_probe.history_pairs import (
    OFFICIAL,
    ROOT,
    archive,
    fields,
    public_case,
)

RUN = ROOT / "official_opsd420_55053_20261209_r1"
DEV = RUN / "migration_to_bupt"
VERIFY = ROOT / "opdevolver_residual_20261208_r4/locked_predictions.jsonl"
SOURCES = {
    "base": (OFFICIAL / "base.jsonl", RUN / "base_official_paced"),
    "sft": (
        ROOT
        / "official_diagnosis_420/run_13867_r2/runs/dev/diagnosis_only/official_140.jsonl",
        RUN / "sft_official_paced",
    ),
    "op300": (DEV / "eval_300/official_140.jsonl", DEV / "eval_300/official_paced"),
    "op420": (
        DEV / "eval_420_r2/official_140.jsonl",
        DEV / "eval_420_r2/official_paced",
    ),
}
POOLS = {
    "all": ("op420", "op300", "base", "sft"),
    "no_opsd": ("base", "sft"),
    "opsd_only": ("op420", "op300"),
    "append_opsd": ("base", "sft", "op300", "op420"),
    "base_op300": ("base", "op300"),
    "base_op420": ("base", "op420"),
}
SCORER = OFFICIAL / "upstream/compute_ai_tutor_eval_metrics.py"
VERDICTS = {
    "base": "197a8a01b76e736fdab368f7e32d8e3d517a4b209a149bae647211f552d34ed7",
    "sft": "1de23bbe8977ddee843160a34791080ee62a9e96951ff0a2a3513689275dfa07",
    "op300": "4840d61df13729c0fb2df2c328cc14311f3c9a1251d5c40bf7cda457b2fd69b5",
    "op420": "575bf752b4e74807c56a64cf871c7e743737806220c0559c47d732a54fd300b3",
}
MANIFEST = "4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861"


def historical_rule(row):
    current = fields(row["question_info"])
    # The last tag is the most specific in the released question hierarchy.
    if not current["concepts"]:
        return None
    skill = current["concepts"][-1]
    attempts = [fields(r["text"]) for r in public_case(row)["prior"]]
    same = [a for a in attempts if skill in a["concepts"]]
    if not same:
        return "Conceptual Gap"
    if any(a["result"] not in ("正确", "错误") for a in same):
        raise ValueError("Unknown historical result")
    correct = sum(a["result"] == "正确" for a in same)
    gap = (current["date"] - max(a["date"] for a in same)).total_seconds() / 86400
    if correct > 0.8 * len(same) and gap > 4:
        return "Recall Failure"
    if correct < 0.5 * len(same):
        return "Conceptual Gap"
    return None


def select(pool, advice, rows):
    if advice:
        for arm in pool:
            if rows[arm]["diagnosis"] == advice:
                return arm
    # Fixed fallback is the first checkpoint, including any failed generation.
    return pool[0]


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    if (
        archive.digest(OFFICIAL / "manifest.json") != MANIFEST
        or archive.digest(VERIFY)
        != "d99f6209624e18cc29d7a2bc12ea11d165130664fb74a7e20911fc98e9324c08"
    ):
        raise ValueError("Unknown input bundle or verifier")
    manifest = archive.read_json(OFFICIAL / "manifest.json")
    ids = manifest["ids"]
    if (
        len(ids) != 140
        or len(set(ids)) != 140
        or archive.digest(OFFICIAL / "inputs.jsonl")
        != manifest["files"]["inputs.jsonl"]
    ):
        raise ValueError("Wrong evaluation set")
    readings = archive.index(archive.rows(VERIFY), "sample_id")
    predictions = {}
    pins = {}
    for arm, (pred, score_dir) in SOURCES.items():
        pin = archive.read_json(score_dir / "settings.json")
        if archive.digest(pred) != pin["pred"] or pin["bundle"] != MANIFEST:
            raise ValueError(arm)
        predictions[arm] = archive.prediction_rows(pred, ids)
        pins[arm] = pin
    plans = {arm: {} for arm in SOURCES}
    plans.update(
        {f"{policy}_{pool}": {} for policy in ("rule", "verifier") for pool in POOLS}
    )
    dev_rows = list(archive.rows(OFFICIAL / "inputs.jsonl"))
    gate, receipt = fit(dev_rows, ids)
    plans["single_pass_switch"] = gate
    archive.write_json(out / "switch_fit.json", receipt)
    for key, row in zip(ids, dev_rows, strict=True):
        if (
            key
            != str(row["uid"])
            + "||"
            + hashlib.sha256(row["question_info"].encode()).hexdigest()
        ):
            raise ValueError("Misaligned public input")
        candidates = {arm: pred[key] for arm, pred in predictions.items()}
        advice = {"rule": historical_rule(row), "verifier": readings[key]["history"]}
        for arm in SOURCES:
            plans[arm][key] = arm
        for policy, label in advice.items():
            for name, pool in POOLS.items():
                plans[f"{policy}_{name}"][key] = select(pool, label, candidates)
    archive.write_json(out / "locked_choices.json", plans)
    # Only after locking all policies open the gold and cached official judgments.
    gold = OFFICIAL / "gold.jsonl"
    settings = {
        "gold": archive.digest(gold),
        "scorer": archive.digest(SCORER),
        "model": "deepseek-v4-flash",
        "base_url": "https://myai.bupt.edu.cn/llm-gw/v1",
        "temperature": 0,
    }
    references = archive.prediction_rows(gold, ids)
    verdicts = {}
    for arm, (_, score_dir) in SOURCES.items():
        if (
            archive.digest(score_dir / "official.metrics.jsonl") != VERDICTS[arm]
            or archive.read_json(score_dir / "judge_version.json")["response_model"]
            != settings["model"]
        ):
            raise ValueError("Unknown cached verdicts or response model")
        if any(pins[arm][k] != v for k, v in settings.items()):
            raise ValueError("Incompatible evaluation protocols")
        verdicts[arm] = archive.prediction_rows(
            score_dir / "official.metrics.jsonl", ids
        )
        for key, row in verdicts[arm].items():
            if (
                row["diagnosis_pred"] != predictions[arm][key]["diagnosis"]
                or row["diagnosis_gold"] != references[key]["diagnosis"]
            ):
                raise ValueError("Misbound official verdict")
    report = {}
    for name, choices in plans.items():
        folder = out / name
        folder.mkdir()
        pred, scores = folder / "official.jsonl", folder / "official.metrics.jsonl"
        archive.write_rows(pred, (predictions[arm][k] for k, arm in choices.items()))
        archive.write_rows(scores, (verdicts[arm][k] for k, arm in choices.items()))
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(SCORER),
                "--pred",
                str(pred),
                "--gold",
                str(gold),
                "--out",
                str(scores),
                "--model",
                settings["model"],
            ],
            capture_output=True,
            encoding="utf-8",
            env=env,
            check=True,
        )
        summary = json.loads(proc.stdout[proc.stdout.index("\n{") + 1 :])
        if (
            summary["new"]
            or summary["already_done"] != 140
            or summary["missing_gold"]
            or summary["samples"] != 140
        ):
            raise ValueError("Unexpected evaluation denominator or cache miss")
        archive.write_json(folder / "official_summary.json", summary)
        report[name] = {
            "correct": summary["diagnosis"]["correct"],
            "macro_f1": summary["diagnosis_macro_f1"],
            "tp": {k: r["tp"] for k, r in summary["diagnosis_per_label"].items()},
            "memory_correct": summary["memory"]["correct"],
        }
    archive.write_json(out / "summary.json", report)
    archive.write_json(
        out / "provenance.json",
        {
            a: {
                **pins[a],
                "verdict_sha256": archive.digest(s / "official.metrics.jsonl"),
            }
            for a, (_, s) in SOURCES.items()
        },
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
