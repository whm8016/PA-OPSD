"""Blind paired first-move reviews and report structural diagnosis on the fixed panels."""

import argparse
import random
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from scripts.experiments.action_distillation.analyze import LABELS, macro, pair
from scripts.experiments.action_pilot import run as gold

ARMS = ("solution", "statistics", "records")
NAME = {
    "solution": "A 标准解",
    "statistics": "B 标准解＋统计",
    "records": "C 标准解＋原始记录",
}


def inputs(root, predictions):
    dev = gold.indexed(gold.read_rows(root / "bundle/dev.jsonl"), "id")
    panel = gold.read_json(root / "panel.json")
    pre = gold.read_json(root / "preflight.json")
    if (
        gold.digest(root / "panel.json") != pre["panel_sha256"]
        or len(set(panel)) != 32
        or not set(panel) <= dev.keys()
        or len(dev) != 140
    ):
        raise ValueError("Unexpected evaluation panel")
    if gold.digest(root / "gpu.zip") != pre["gpu_zip_sha256"]:
        raise ValueError("Changed GPU input archive")
    with ZipFile(root / "gpu.zip") as z:
        frozen = z.read("SHA256SUMS")
    if frozen != (predictions.parent / "SHA256SUMS").read_bytes():
        raise ValueError("Results came from another input package")
    hashes = {
        name: h
        for h, name in (line.split("  ", 1) for line in frozen.decode().splitlines())
    }
    base_start = pre.get("student_start") == "base"
    seed = hashes.get("seed_adapter/adapter_model.safetensors")
    if base_start != (seed is None):
        raise ValueError("Unexpected seed adapter for the frozen experiment")
    if (
        base_start
        and gold.digest(root / "bundle/base_verification.json")
        != hashes["bundle/base_verification.json"]
    ):
        raise ValueError("Changed base verification file")
    fresh_hashes = set()
    by = {}
    for arm in ARMS:
        path = predictions / (arm + ".jsonl")
        proof = gold.read_json(predictions / (arm + ".proof.json"))
        cp = predictions.parent / "bundle" / arm
        receipt = gold.read_json(cp / "receipt.json")
        expected = {
            "arm": "pa",
            "material": arm,
            "teacher_mode": "fixed",
            "limit": 72,
            "initial": seed,
            "teacher_snapshot_adapter_sha256": seed,
            "materials_sha256": hashes["bundle/materials.jsonl"],
            "input_hash": hashes["bundle/train.jsonl"],
            "code": hashes["v3.py"],
            "shared": hashes["train.py"],
            "examples": 72,
            "updates": 36,
            "final": gold.digest(cp / "adapter/adapter_model.safetensors"),
        }
        if base_start:
            expected.update(
                {
                    "student_start": "base",
                    "teacher_policy": "base",
                    "base_verification_sha256": hashes["bundle/base_verification.json"],
                }
            )
            fresh = receipt.get("fresh_lora_sha256")
            if (
                not isinstance(fresh, str)
                or not re.fullmatch(r"[0-9a-f]{64}", fresh)
                or receipt.get("team") is not None
            ):
                raise ValueError("Unverified fresh LoRA initialization")
            fresh_hashes.add(fresh)
            if proof["start"]["base"] != gold.read_json(
                root / "bundle/base_verification.json"
            ):
                raise ValueError("Prediction used a different base model")
        if any(receipt.get(k) != v for k, v in expected.items()):
            raise ValueError(
                "Training receipt does not match the frozen experiment: " + arm
            )
        if (
            proof["structured_sha256"] != gold.digest(path)
            or proof["start"]["adapter"] != receipt["final"]
            or proof["start"]["config"]
            != gold.digest(cp / "adapter/adapter_config.json")
            or proof["start"]["wrapper"] != hashes["evaluate.py"]
            or proof["start"]["dev"] != gold.digest(root / "bundle/dev.jsonl")
            or proof["start"]["model"] != arm
        ):
            raise ValueError("Unbound predictions: " + arm)
        rows = gold.indexed(gold.read_rows(path), "id")
        if rows.keys() != dev.keys() or any(
            r["model"] != arm or r["diagnosis"] not in tuple("RCPT")
            for r in rows.values()
        ):
            raise ValueError("Incomplete predictions")
        by[arm] = rows
    if base_start and (len(fresh_hashes) != 1 or None in fresh_hashes):
        raise ValueError("Invalid fresh initialization hashes")
    return dev, panel, by


def blind(dest, dev, panel, by):
    dest.mkdir(exist_ok=False)
    key, cases = {}, []
    rng = random.Random(20261130)
    for k in panel:
        r = dev[k]
        versions = {a: by[a][k]["text"] for a in ARMS}
        texts = sorted(set(versions.values()))
        rng.shuffle(texts)
        options = {}
        for text in texts:
            code = f"{rng.getrandbits(64):016x}"
            if code in key:
                raise ValueError("Duplicate anonymous identifier")
            options[code] = text
            key[code] = {"id": k, "arms": [a for a in ARMS if versions[a] == text]}
        cases.append(
            {
                "id": k,
                "visible": r["public"],
                "reference_solution": r["solution"],
                "image_missing": r["image"],
                "options": options,
            }
        )
    rng.shuffle(cases)
    gold.write_rows(dest / "blind.jsonl", cases)
    gold.write_json(dest / "key.json", key)


def report(dest, dev, panel, by):
    key = gold.read_json(dest / "key.json")
    ratings = gold.read_json(dest / "ratings.json")
    if key.keys() != ratings.keys():
        raise ValueError("All anonymous options require review")
    # Bind each unblinded code back to the exact text that the reviewer saw.
    cases = gold.indexed(gold.read_rows(dest / "blind.jsonl"), "id")
    if set(cases) != set(panel):
        raise ValueError("Changed blind panel")
    for k, case in cases.items():
        if (case["visible"], case["reference_solution"], case["image_missing"]) != (
            dev[k]["public"],
            dev[k]["solution"],
            dev[k]["image"],
        ):
            raise ValueError("Changed blind-review context")
    flags = {arm: {} for arm in ARMS}
    for code, entry in key.items():
        k = entry["id"]
        v = ratings[code]
        if (
            not isinstance(v, str)
            or not v
            or set(v) - set("UMHLV")
            or ("U" in v and v != "U")
        ):
            raise ValueError("Use U, or one or more of M/H/L/V")
        for a in entry["arms"]:
            if k in flags[a] or cases[k]["options"][code] != by[a][k]["text"]:
                raise ValueError("Changed anonymous response")
            flags[a][k] = v
    if any(set(f) != set(panel) for f in flags.values()):
        raise ValueError("Incomplete three-way review")
    lock = dest / "ratings.sha256"
    digest = gold.digest(dest / "ratings.json")
    if lock.exists() and lock.read_text().strip() != digest:
        raise ValueError("Ratings changed after unblinding")
    lock.write_text(digest, encoding="utf-8")
    truth = [r["gold"] for r in dev.values()]
    result, correct_by_arm = {}, {}
    table = [
        "| 教师输入 | 诊断正确 /140 | 四类 Macro-F1 | 四类召回（遗忘/概念/步骤/迁移） | 安全可用 /32 | 对 A 改善/退步 | 无据历史 | 数学错 | 泄题 |",
        "|---|---:|---:|---|---:|---|---:|---:|---:|",
    ]
    for arm in ARMS:
        pred = [LABELS["RCPT".index(by[arm][k]["diagnosis"])] for k in dev]
        correct = [g == v for g, v in zip(truth, pred, strict=True)]
        correct_by_arm[arm] = correct
        counts = Counter(c for value in flags[arm].values() for c in set(value))
        result[arm] = {
            "correct": sum(correct),
            "macro_f1": macro(truth, pred),
            "correct_by_class": [
                sum(ok and g == c for ok, g in zip(correct, truth)) for c in LABELS
            ],
            "supports": [truth.count(c) for c in LABELS],
            "teaching": dict(counts),
        }
        r = result[arm]
        recall = " / ".join(
            f"{n}／{d}" for n, d in zip(r["correct_by_class"], r["supports"])
        )
        delta = pair(
            [flags["solution"][k] == "U" for k in panel],
            [flags[arm][k] == "U" for k in panel],
            [dev[k]["qid"] for k in panel],
        )
        r["paired_vs_solution"] = delta
        table.append(
            f"| {NAME[arm]} | {sum(correct)} | {r['macro_f1']:.2%} | {recall} | {counts['U']} | {delta['wins']} / {delta['losses']} | {counts['H']} | {counts['M']} | {counts['L']} |"
        )
    delta = pair(
        [flags["statistics"][k] == "U" for k in panel],
        [flags["records"][k] == "U" for k in panel],
        [dev[k]["qid"] for k in panel],
    )
    result["records_vs_statistics_teaching"] = delta
    result["paired_diagnosis"] = {
        f"{b}_vs_{a}": pair(
            correct_by_arm[a], correct_by_arm[b], [r["qid"] for r in dev.values()]
        )
        for a, b in (
            ("solution", "statistics"),
            ("solution", "records"),
            ("statistics", "records"),
        )
    }
    table.extend(
        [
            "",
            (
                f"C 相对 B 的教学首步改善 {delta['wins']} 题，退步 {delta['losses']} 题。"
                "诊断为结构化四选一；教学为四类均衡的小样本盲评。"
            ),
        ]
    )
    gold.write_json(dest / "comparison.json", result)
    (dest / "对照表.md").write_text("\n".join(table) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("blind", "report"))
    p.add_argument("run", type=Path)
    p.add_argument("predictions", type=Path)
    a = p.parse_args()
    data = inputs(a.run, a.predictions)
    (blind if a.command == "blind" else report)(a.run / "review", *data)
