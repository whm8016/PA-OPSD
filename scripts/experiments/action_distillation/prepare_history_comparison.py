"""Freeze the three teacher views and package one AutoDL validation queue."""

import argparse
import json
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tokenizers import Tokenizer

from scripts.experiments.action_pilot import run as gold
from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.diagnosis_probe.offline import history_statistics

HERE = Path(__file__).resolve().parent
ARCHIVE = gold.ROOT / "outputs/pa_opsd/v3_full_20261127_run1"
ARMS = ("solution", "statistics", "records")


def sources(current, history):
    now = fields(current)
    if now["date"] is None:
        raise ValueError("Missing current time")
    past, candidates = [], []
    for pos, text in enumerate(history, 1):
        row = fields(text)
        if row["date"] is None or row["date"] > now["date"]:
            raise ValueError("Unverified history time")
        if row["date"] == now["date"]:
            continue
        past.append((row["date"], pos, text))
        common = sorted(set(now["concepts"]).intersection(row["concepts"]))
        if common and row["result"] in ("正确", "错误"):
            candidates.append(
                {
                    "position": pos,
                    "qid": row["qid"],
                    "common": common,
                    "time": row["date"].isoformat(),
                    "outcome": row["result"],
                    "raw": text,
                }
            )
    newest = sorted(candidates, key=lambda r: (r["time"], r["position"]), reverse=True)
    selected = newest[:1]
    if selected:
        opposite = next(
            (r for r in newest if r["outcome"] != selected[0]["outcome"]), None
        )
        selected.extend([opposite] if opposite else newest[1:2])
    stats = history_statistics([text for _, _, text in sorted(past)], current)
    return stats, selected


def excerpt(tok, text, limit):
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) <= limit:
        return text
    return tok.decode(ids[:limit], skip_special_tokens=False).rstrip("\ufffd") + "…"


def material(tok, row, current, history):
    stats, records = sources(current, history)
    solution = "标准解与解析\n" + excerpt(tok, row["solution"].strip(), 310)
    statistics = (
        solution
        + "\n历史统计\n"
        + json.dumps(stats, ensure_ascii=False, separators=(",", ":"))
    )
    notes = []
    for r in records:
        # Metadata is retained even if the original historical problem text is long.
        headline = f"历史第{r['position']}条 题号{r['qid']} {r['time']} {r['outcome']} 共同知识点：{','.join(r['common'])}"
        body = r["raw"].split("\n知识点:", 1)[0]
        notes.append(headline + "\n" + excerpt(tok, body, 105))
    record_view = solution + (
        "\n相关历史原始记录\n" + "\n".join(notes) if notes else ""
    )
    views = {"solution": solution, "statistics": statistics, "records": record_view}
    sizes = {
        k: len(tok.encode(v, add_special_tokens=False).ids) for k, v in views.items()
    }
    if max(sizes.values()) > 768:
        raise ValueError(f"Teacher prompt segment too long for {row['id']}: {sizes}")
    return {"id": row["id"], **views}, {
        "id": row["id"],
        "statistics": stats,
        "records": records,
        "private_tokens": sizes,
    }


def prepare(out, tokenizer, *, base_start=False):
    out.mkdir(parents=True, exist_ok=False)
    dataset = out / "bundle"
    dataset.mkdir()
    cfg = gold.read_json(ARCHIVE / "protocol.json")
    cfg["student_start"] = "base" if base_start else "gold_sft"
    cfg["budget"] = (
        "72 on-policy examples, 36 AdamW updates, LR 1e-5, "
        "rollout temperature 0.7, teaching text top-p 0.9"
    )
    for name in ("train", "dev"):
        path = ARCHIVE / (name + ".jsonl")
        if gold.digest(path) != cfg["sha256"][name]:
            raise ValueError(f"Archived {name} has changed")
        shutil.copyfile(path, dataset / path.name)
    train = gold.indexed(gold.read_rows(dataset / "train.jsonl"), "id")
    dev = list(gold.read_rows(dataset / "dev.jsonl"))
    ids = cfg["train_ids"]
    if len(set(ids)) != 72 or len(dev) != 140 or set(ids) & {r["id"] for r in dev}:
        raise ValueError("Unexpected split")
    wanted = set(ids) | {r["id"] for r in dev}
    raw = {}
    for r in gold.read_rows(gold.REPRO / "gold_inputs.jsonl"):
        key = gold.history_key(r)
        if key in wanted:
            if key in raw:
                raise ValueError("Duplicate source")
            raw[key] = r
    if set(raw) != wanted:
        raise ValueError("Missing source histories")
    pin = gold.read_json(ARCHIVE / "base_verification.json")
    if gold.digest(tokenizer) != pin["verified"]["tokenizer.json"]:
        raise ValueError("Use tokenizer.json from the pinned base model")
    tok = Tokenizer.from_file(str(tokenizer))
    views, audit = [], []
    for key in ids:
        r = raw[key]
        view, trace = material(tok, train[key], r["question_info"], r["history_info"])
        views.append(view)
        audit.append(trace)
    gold.write_rows(dataset / "materials.jsonl", views)
    gold.write_rows(out / "material_audit.jsonl", audit)
    cfg["sha256"]["materials"] = gold.digest(dataset / "materials.jsonl")
    gold.write_json(dataset / "protocol.json", cfg)
    # Equal class weighting on the teaching panel; keep cases without related records.
    panel = []
    for label in gold.LABELS:
        groups = {False: [], True: []}
        for r in dev:
            if r["gold"] == label and not r["image"]:
                key = r["id"]
                h = raw[key]
                _, records = sources(h["question_info"], h["history_info"])
                groups[bool(records)].append(key)
        for group in groups.values():
            group.sort(
                key=lambda k: sha256(("teacher-panel-v1|" + k).encode()).digest()
            )
        chosen = groups[False][:1] + groups[True][:7]
        rest = [k for k in groups[False] + groups[True] if k not in chosen]
        chosen.extend(rest[: 8 - len(chosen)])
        if len(chosen) != 8:
            # Some classes have fewer than eight text-only cases. Preserve class coverage.
            extra = [
                r["id"] for r in dev if r["gold"] == label and r["id"] not in chosen
            ]
            chosen.extend(extra[: 8 - len(chosen)])
        panel.extend(chosen)
    if len(set(panel)) != 32:
        raise ValueError("Incomplete teaching panel")
    gold.write_json(out / "panel.json", panel)
    shutil.copyfile(
        ARCHIVE / "base_verification.json", dataset / "base_verification.json"
    )
    files = {
        str(p.relative_to(out)).replace("\\", "/"): p
        for p in dataset.rglob("*")
        if p.is_file()
    }
    if not base_start:
        for name in gold.ADAPTER_FILES:
            files["seed_adapter/" + name] = gold.GOLD_SFT / name
    for name in (
        "train.py",
        "v3.py",
        "evaluate.py",
        "provenance.py",
        "run_history_comparison.sh",
        "verify_history_queue.py",
    ):
        files[name] = HERE / name
    hashes = {name: gold.digest(p) for name, p in files.items()}
    if (
        not base_start
        and hashes["seed_adapter/adapter_model.safetensors"]
        != "40be07306e9070de6b47d9dfdd372ae7a6183b81aad1d728ae27141f4f37313b"
    ):
        raise ValueError("Wrong starting checkpoint")
    with ZipFile(out / "gpu.zip", "x", ZIP_DEFLATED) as z:
        for name, p in files.items():
            z.write(p, name)
        z.writestr("SHA256SUMS", "".join(f"{h}  {k}\n" for k, h in hashes.items()))
    gold.write_json(
        out / "preflight.json",
        {
            "train": len(ids),
            "dev": len(dev),
            "panel": len(panel),
            "panel_images": sum(r["image"] for r in dev if r["id"] in panel),
            "panel_classes": dict(Counter(r["gold"] for r in dev if r["id"] in panel)),
            "history_count": dict(Counter(len(r["records"]) for r in audit)),
            "max_tokens": {k: max(r["private_tokens"][k] for r in audit) for k in ARMS},
            "train_classes": dict(Counter(train[k]["gold"] for k in ids)),
            "source_tokenizer": gold.digest(tokenizer),
            "panel_sha256": gold.digest(out / "panel.json"),
            "gpu_zip_sha256": gold.digest(out / "gpu.zip"),
            "sealed_used": False,
            "status": "prepared",
            "student_start": cfg["student_start"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--start-from-base", action="store_true")
    args = parser.parse_args()
    prepare(args.out, args.tokenizer, base_start=args.start_from_base)
