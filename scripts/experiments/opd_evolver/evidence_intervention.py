"""Prepare and run the zero-update LongTutor history-highlighting experiment."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.diagnosis_probe import eval_official_labels as evaluation
from scripts.experiments.diagnosis_probe import official_labels as data
from scripts.experiments.gold_evidence_first import scale
from scripts.experiments.longtutor_reeval import run as archive

from .diagnosis_privilege_data import cited_facts
from .slow_cycle_data import OFFICIAL

RUN = Path("outputs/pa_opsd/official_opsd420_55053_20261209_r1")
FINAL = RUN / "migration_to_bupt/eval_420_r2"
STUDENT = "official_opsd420"
MODELS = (archive.BASE_NAME, STUDENT)
ARMS = ("related", "control")
LABELS = ("Recall Failure", "Procedural Error")
HEADING = "以下两条是从上方作答历史中摘录的原记录。"
WEIGHTS = "4c8cba5fb5575bee2e5d01eb79790097ff2513665c518e4e6092ccac511cd587"
CONFIG = "9dd46aca2639ca9fdbb9b0eaee1fac46ceefbd7d603bfbb6fe5fb2675cb7eeda"
PRED = "12370dd28176387ed12433021f81c01e8c4c3e80cc91ec6eb686bfb1dcb4398c"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def match_records(sample, lengths):
    """Index strictly earlier attempts; prefer specific shared tags, then recency."""
    history = sample["history_info"]
    current = fields(sample["question_info"])
    tags = set(current["concepts"])
    records = [fields(text) for text in history]
    if not current["date"] or any(
        not r["date"] or r["date"] > current["date"] for r in records
    ):
        raise ValueError("Missing time or future history")
    usable = [
        i
        for i, r in enumerate(records)
        if r["date"] < current["date"]
        and r["qid"]
        and r["qid"] != current["qid"]
        and r["concepts"]
        and r["result"] in ("正确", "错误")
        and "-image" not in history[i]
    ]
    frequency = Counter(tag for i in usable for tag in records[i]["concepts"])
    related = [
        i
        for i in usable
        if set(current["concepts"][-2:]).intersection(records[i]["concepts"])
    ]
    controls = [i for i in usable if tags.isdisjoint(records[i]["concepts"])]

    def priority(i):
        overlap = tags.intersection(records[i]["concepts"])
        return (
            min(frequency[tag] for tag in overlap),
            -len(overlap),
            current["date"] - records[i]["date"],
            i,
        )

    pairs, used = [], set()
    for i in sorted(related, key=priority):
        r = records[i]
        if r["qid"] in used:
            continue
        choices = []
        for j in controls:
            c = records[j]
            days = abs((c["date"] - r["date"]).total_seconds()) / 86400
            delta = abs(lengths[i] - lengths[j])
            if (
                c["qid"] not in used
                and c["qid"] != r["qid"]
                and c["result"] == r["result"]
                and days <= 7
                and delta <= max(4, 0.2 * lengths[i])
            ):
                choices.append((delta, days, j))
        if choices:
            delta, days, j = min(choices)
            pairs.append(
                {
                    "related": i,
                    "control": j,
                    "token_difference": delta,
                    "days_difference": days,
                }
            )
            used.update((r["qid"], records[j]["qid"]))
        if len(pairs) == 2:
            return pairs
    return []


def highlighted(sample, positions):
    history = sample["history_info"]
    if (
        len(history) != 199
        or len(set(positions)) != 2
        or not all(0 <= i < 199 for i in positions)
    ):
        raise ValueError("Expected two distinct positions in the 199-record history")
    excerpt = HEADING + "\n" + "\n\n".join(history[i] for i in sorted(positions))
    return dict(sample, history_info=[*history, excerpt])


def cached_controls(folder, ids, sample_gold, manifest):
    baseline = {}
    for model, pred, sha, scores in (
        (
            archive.BASE_NAME,
            OFFICIAL / "base.jsonl",
            manifest["files"]["base.jsonl"],
            RUN / "base_official_paced",
        ),
        (STUDENT, FINAL / "official_140.jsonl", PRED, FINAL / "official_paced"),
    ):
        data.checked(pred, sha)
        settings = archive.read_json(scores / "settings.json")
        if (
            settings["pred"] != sha
            or settings["gold"] != manifest["files"]["gold.jsonl"]
            or settings["bundle"] != evaluation.BUNDLE
            or settings["scorer"]
            != manifest["files"]["upstream/compute_ai_tutor_eval_metrics.py"]
            or settings["model"] != "deepseek-v4-flash"
            or settings["base_url"] != "https://myai.bupt.edu.cn/llm-gw/v1"
            or archive.read_json(scores / "judge_version.json")["response_model"]
            != settings["model"]
        ):
            raise ValueError("Cached official scores are from a different protocol")
        predictions = archive.prediction_rows(pred, manifest["ids"])
        metrics = archive.prediction_rows(
            scores / "official.metrics.jsonl", manifest["ids"]
        )
        for k in ids:
            if (
                metrics[k]["diagnosis_pred"] != predictions[k]["diagnosis"]
                or metrics[k]["diagnosis_gold"] != sample_gold[k]["diagnosis"]
            ):
                raise ValueError("Cached labels and official metric rows disagree")
        archive.write_rows(
            folder / f"{model}.plain.metrics.jsonl", (metrics[k] for k in ids)
        )
        baseline[model] = {
            "prediction": sha,
            "official_metrics": archive.digest(scores / "official.metrics.jsonl"),
        }
    return baseline


def training_pairs(out, dev_ids):
    cohort = archive.read_json(
        Path("outputs/pa_opsd/gold_evidence_first/inputs_v1/manifest.json")
    )["ids"]["sft"]
    if data.cohort_hash(cohort) != data.COHORT or set(cohort) & set(dev_ids):
        raise ValueError("Wrong training cohort")
    repro = archive.REPRO
    checks = archive.index(
        archive.rows(data.checked(repro / "prompt_checks.jsonl", data.PROMPT_INDEX)),
        "_key",
    )
    numbers = {checks[k]["row"] for k in cohort}
    histories = data.selected_lines(
        data.checked(repro / "gold_inputs.jsonl", data.HISTORIES), numbers
    )
    annotations = data.selected_lines(
        data.checked(repro / "upstream" / archive.GOLD_FILE, data.GOLD), numbers
    )
    predictions = archive.index(
        archive.rows(
            data.checked(repro / "autodl_5090_20765/preds.jsonl", data.PREDICTIONS)
        ),
        "_key",
    )
    groups = {label: [] for label in LABELS}
    for k in cohort:
        n = checks[k]["row"]
        q, gold, pred = histories[n], annotations[n], predictions[k]
        if (
            gold["_key"] != k
            or k
            != str(q["uid"])
            + "||"
            + hashlib.sha256(q["question_info"].encode()).hexdigest()
        ):
            raise ValueError("Mismatched training case")
        if (
            gold["diagnosis"] in groups
            and pred["diagnosis"] == LABELS[1]
            and "-image" not in q["question_info"]
        ):
            problem = (
                "历史作答\n"
                + "\n\n".join(q["history_info"])
                + "\n当前题\n"
                + q["question_info"]
            )
            groups[gold["diagnosis"]].append(
                {
                    "id": k,
                    "question": q["question_info"],
                    "gold": gold["diagnosis"],
                    "prediction": pred["diagnosis"],
                    "model_reason": pred["reason"],
                    "annotated_reason": gold["reason"],
                    "verified_citations": cited_facts(problem, gold["reason"]),
                }
            )
    pairs = []
    for wrong in groups[LABELS[0]]:
        tags = set(fields(wrong["question"])["concepts"][-2:])
        candidates = [
            (len(tags.intersection(fields(r["question"])["concepts"][-2:])), r["id"], r)
            for r in groups[LABELS[1]]
        ]
        if candidates and max(candidates)[0]:
            _, _, correct = max(candidates)
            pairs.append({"wrong": wrong, "correct": correct})
            groups[LABELS[1]].remove(correct)
    archive.write_rows(out / "training_case_pairs.jsonl", pairs)
    return len(pairs)


def prepare(out, tokenizer):
    from transformers import AutoTokenizer

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Start Python with PYTHONHASHSEED=0")
    bundle = OFFICIAL.resolve()
    manifest = evaluation.dev_inputs(bundle)
    for name, sha in archive.read_json(bundle / "base_model.json")[
        "config_and_tokenizer_sha256"
    ].items():
        data.checked(tokenizer / name, sha)
    if any(
        (tokenizer / k).exists()
        for k in ("chat_template.jinja", "chat_template.json", "chat_templates")
    ):
        raise ValueError("Tokenizer template override")
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    official = archive.load_upstream(bundle)
    gold = archive.index(archive.rows(bundle / "gold.jsonl"), "_key")
    samples = archive.index(archive.rows(bundle / "inputs.jsonl"), "_key")
    candidates = {label: [] for label in LABELS}
    coverage = []
    for key in manifest["ids"]:
        row = samples[key]
        if official._sample_key(row) != key or len(row["history_info"]) != 199:
            raise ValueError("Wrong history or key")
        label = gold[key]["diagnosis"]
        if label not in candidates or "-image" in row["question_info"]:
            continue
        lengths = tok(
            row["history_info"], add_special_tokens=False, return_length=True
        )["length"]
        pairs = match_records(row, lengths)
        coverage.append({"id": key, "label": label, "eligible": bool(pairs)})
        if pairs:
            candidates[label].append((key, pairs))
    # Freeze a small balanced panel without reading either model's predictions.
    per_class = min(12, *(len(group) for group in candidates.values()))
    if not per_class:
        raise ValueError("No paired cohort")
    panel = [
        item
        for group in candidates.values()
        for item in sorted(group, key=lambda p: fingerprint(p[0]))[:per_class]
    ]
    ids = [key for key, _ in panel]
    queries = {
        k: {"_key": k, "memory": [{"query": q["query"]} for q in gold[k]["memory"]]}
        for k in ids
    }
    audit = []
    for arm in ARMS:
        path = out / arm
        path.mkdir()
        shutil.copytree(
            bundle / "upstream",
            path / "upstream",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        material = []
        for k, pairs in panel:
            row = samples[k]
            original = official._build_prompts(row, queries[k])
            if (
                fingerprint(original) != manifest["prompt_sha256"][k]
                or len(queries[k]["memory"]) != 3
            ):
                raise ValueError("Different original prompt")
            item = highlighted(
                {f: row[f] for f in ("uid", "_key", "history_info", "question_info")},
                [p[arm] for p in pairs],
            )
            prompt = official._build_prompts(item, queries[k])
            prefix = "### INTERACTION HISTORY\n" + "\n\n".join(row["history_info"])
            if (
                not original[1].startswith(prefix)
                or prompt
                != (
                    original[0],
                    prefix
                    + "\n\n"
                    + item["history_info"][-1]
                    + original[1][len(prefix) :],
                )
                or official._sample_key(item) != k
            ):
                raise ValueError(
                    "Highlight changed the official task or displaced history"
                )
            rendered = tok.apply_chat_template(
                official.build_messages(*prompt),
                tokenize=False,
                add_generation_prompt=True,
            )
            length = len(
                tok.encode(rendered, add_special_tokens=False, truncation=False)
            )
            if length + archive.EVAL["max_tokens"] > archive.EVAL["max_model_len"]:
                raise ValueError("Prompt would truncate")
            audit.append(
                {
                    "id": k,
                    "arm": arm,
                    "pairs": pairs,
                    "prompt_sha256": fingerprint(prompt),
                    "tokens": length,
                }
            )
            material.append(item)
        archive.write_rows(path / "inputs.jsonl", material)
        archive.write_rows(path / "queries.jsonl", queries.values())
        archive.write_json(path / "manifest.json", {"ids": ids})
    archive.write_rows(out / "gold.jsonl", (gold[k] for k in ids))
    archive.write_rows(out / "audit.jsonl", audit)
    archive.write_rows(out / "coverage.jsonl", coverage)
    cached = cached_controls(out, ids, gold, manifest)
    n_pairs = training_pairs(out, manifest["ids"])
    archive.write_json(
        out / "plan.json",
        {
            "ids": ids,
            "training_pairs": n_pairs,
            "plain": cached,
            "eligible": {label: len(v) for label, v in candidates.items()},
            "max_tokens": max(r["tokens"] for r in audit),
            "files": {
                p.relative_to(out).as_posix(): archive.digest(p)
                for p in out.rglob("*")
                if p.is_file()
            },
            "bundle": evaluation.BUNDLE,
            "adapter": WEIGHTS,
            "implementation": archive.digest(Path(__file__)),
        },
    )


def run(packet, out, model, adapter, bundle, port):
    plan = archive.read_json(packet / "plan.json")
    if os.getenv("PYTHONHASHSEED") != "0" or plan["bundle"] != evaluation.BUNDLE:
        raise ValueError("Unexpected generation protocol")
    evaluation.dev_inputs(bundle)
    scale.verify_runtime(model, bundle, Path(sys.executable))
    data.checked(adapter / "adapter_model.safetensors", WEIGHTS)
    data.checked(adapter / "adapter_config.json", CONFIG)
    if plan["implementation"] != archive.digest(Path(__file__)):
        raise ValueError("Prepared by a different implementation")
    for name, sha in plan["files"].items():
        data.checked(packet / name, sha)
    binding = {
        "plan": archive.digest(packet / "plan.json"),
        "adapter": WEIGHTS,
        "config": CONFIG,
    }
    ids = plan["ids"]
    names = [
        f"{arm}/{name}/official_{len(ids)}.jsonl" for arm in ARMS for name in MODELS
    ]
    with archive.lock_output(out):
        if not (out / "settings.json").exists() and any(
            p.name != ".run.lock" for p in out.iterdir()
        ):
            raise ValueError("Unbound existing experiment directory")
        archive.bind_output(out, "settings.json", binding)
        if (out / "generation.json").exists():
            receipt = archive.read_json(out / "generation.json")
            if receipt != {
                **binding,
                "predictions": {name: archive.digest(out / name) for name in names},
            }:
                raise ValueError("Completed generation has changed")
            return
        for arm in ARMS:
            dest = out / arm
            dest.mkdir(exist_ok=True)
            for model_name in MODELS:
                path = dest / model_name / f"official_{len(ids)}.jsonl"
                if path.exists():
                    evaluation.recover_generation(path, ids)
            scale.infer(
                (packet / arm).resolve(),
                model.resolve(),
                dest.resolve(),
                Path(sys.executable),
                port,
                adapter_paths={STUDENT: adapter.resolve()},
                tests="queries.jsonl",
                include_base=True,
                run_sizes=(len(plan["ids"]),),
            )
        archive.write_json(
            out / "generation.json",
            dict(
                **binding,
                predictions={name: archive.digest(out / name) for name in names},
            ),
        )


def score(packet, generated, out, bundle):
    provider = evaluation.judge_provider()
    if (
        provider.model != "deepseek-v4-flash"
        or provider.url != "https://myai.bupt.edu.cn/llm-gw/v1"
    ):
        raise ValueError("Select the same BUPT judge as the cached controls")
    plan = archive.read_json(packet / "plan.json")
    ids = plan["ids"]
    receipt = archive.read_json(generated / "generation.json")
    if (
        receipt["plan"] != archive.digest(packet / "plan.json")
        or receipt["adapter"] != WEIGHTS
    ):
        raise ValueError("Unmatched generations")
    data.checked(packet / "gold.jsonl", plan["files"]["gold.jsonl"])
    report = {}
    for model in MODELS:
        baseline = f"{model}.plain.metrics.jsonl"
        scores = {
            "plain": archive.prediction_rows(
                data.checked(packet / baseline, plan["files"][baseline]), ids
            )
        }
        for arm in ARMS:
            rel = f"{arm}/{model}/official_{len(ids)}.jsonl"
            pred = data.checked(generated / rel, receipt["predictions"][rel])
            dest = out / model / arm
            evaluation.score_predictions(
                bundle.resolve(),
                pred.resolve(),
                dest.resolve(),
                receipt["predictions"][rel],
                ids,
                gold_path=(packet / "gold.jsonl").resolve(),
            )
            version = archive.read_json(dest / "judge_version.json")["response_model"]
            all_empty = all(not row["content"].strip() for row in archive.rows(pred))
            if version != "deepseek-v4-flash" and not (version is None and all_empty):
                raise ValueError("Official judge differs from the reference")
            scores[arm] = archive.prediction_rows(dest / "official.metrics.jsonl", ids)
        paired = []
        for k in ids:
            label = scores["plain"][k]["diagnosis_gold"]
            if any(
                rows[k]["diagnosis_gold"] != label
                or str(rows[k].get("content_reason")).startswith("worker_error:")
                for rows in scores.values()
            ):
                raise ValueError("Unmatched official scoring or worker failure")
            paired.append(
                {
                    "id": k,
                    "gold": label,
                    "predictions": {
                        a: s[k]["diagnosis_pred"] for a, s in scores.items()
                    },
                    **{a: s[k]["diagnosis_correct"] for a, s in scores.items()},
                }
            )
        archive.write_rows(out / model / "paired.jsonl", paired)
        report[model] = {
            label: {
                "total": sum(r["gold"] == label for r in paired),
                **{
                    arm: sum(r[arm] for r in paired if r["gold"] == label)
                    for arm in scores
                },
            }
            for label in LABELS
        }
    archive.write_json(out / "paired_summary.json", {"n": len(ids), "correct": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, args in (
        ("prepare", ("out", "tokenizer")),
        ("run", ("packet", "out", "model", "adapter", "bundle")),
        ("score", ("packet", "generated", "out", "bundle")),
    ):
        cmd = sub.add_parser(name)
        for arg in args:
            cmd.add_argument("--" + arg, required=True, type=Path)
        if name == "run":
            cmd.add_argument("--port", type=int, default=18049)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "prepare":
        out = args["out"]
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            raise FileExistsError(out)
        with TemporaryDirectory(dir=out.parent) as tmp:
            staged = Path(tmp) / "packet"
            staged.mkdir()
            prepare(staged, args["tokenizer"])
            staged.rename(out)
    else:
        {"run": run, "score": score}[command](**args)


if __name__ == "__main__":
    main()
