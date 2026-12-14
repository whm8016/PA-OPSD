"""Frozen-base oracle citation test on the fixed LongTutor development split."""

import argparse
import math
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.diagnosis_probe import eval_official_labels as evaluation
from scripts.experiments.diagnosis_probe import official_labels as data
from scripts.experiments.diagnosis_probe.history_pairs import public_case
from scripts.experiments.gold_evidence_first import scale
from scripts.experiments.longtutor_reeval import run as a

from .evidence_intervention import fingerprint

ARMS = ("cited", "other")
HEADER = "以下内容摘自上方作答历史。"


def mentioned(reason):
    """Same bracket/list/bounded-range convention as the audited training targets."""
    ids = set()
    for group in re.findall(r"\[\s*(\d+(?:\s*[,，、]\s*\d+)*)\s*\]", reason):
        ids.update(re.findall(r"\d+", group))
    for pattern in (
        r"\[(\d+)\s*[-–—~至到]\s*(\d+)\]",
        r"\[(\d+)\]\s*[-–—~至到]\s*\[(\d+)\]",
    ):
        for start, end in re.findall(pattern, reason):
            if 0 <= int(end) - int(start) <= 10:
                ids.update(str(v) for v in range(int(start), int(end) + 1))
    return ids


def match(sample, reason, tok):
    from scipy.optimize import linear_sum_assignment

    refs = mentioned(reason)
    history = sample["history_info"]
    counts = Counter(fields(t)["qid"] for t in history)
    current = fields(sample["question_info"])
    records = {}
    for event in public_case(sample)["prior"]:
        i = event["position"] - 1
        h = fields(event["text"])
        if (
            counts[h["qid"]] == 1
            and h["qid"] != current["qid"]
            and h["result"] in ("正确", "错误")
        ):
            records[i] = h
    cited = [i for i, h in records.items() if h["qid"] in refs]
    if not cited:
        return []
    others = [i for i, h in records.items() if h["qid"] not in refs]
    lengths = tok(history, add_special_tokens=False, return_length=True)["length"]

    def gaps(i, j):
        days = abs((records[i]["date"] - records[j]["date"]).total_seconds()) / 86400
        return days, abs(math.log(lengths[i] / lengths[j]))

    def cost(i, j):
        if records[i]["result"] != records[j]["result"]:
            return math.inf
        days, ratio = gaps(i, j)
        return days / 7 + ratio / math.log(1.2)

    def close(i, j):
        return gaps(i, j)[0] <= 7 and abs(lengths[i] - lengths[j]) <= max(
            4, 0.2 * lengths[i]
        )

    costs = [[cost(i, j) for j in others] for i in cited]
    penalty = 1 + len(cited) * max(
        v for line in costs for v in line if math.isfinite(v)
    )
    row, col = linear_sum_assignment(
        [
            [v + (0 if close(i, j) else penalty) for j, v in zip(others, line)]
            for i, line in zip(cited, costs)
        ]
    )
    if len(row) != len(cited):
        raise ValueError("Incomplete matching")
    pairs = []
    for ri, ci in zip(row, col):
        i, j = cited[ri], others[ci]
        days, _ = gaps(i, j)
        pairs.append(
            {
                "cited": i,
                "other": j,
                "cited_id": records[i]["qid"],
                "other_id": records[j]["qid"],
                "result": records[i]["result"],
                "days_difference": days,
                "close": close(i, j),
                "cited_tokens": lengths[i],
                "other_tokens": lengths[j],
            }
        )
    return pairs


def prepare(bundle, tokenizer, out):
    from transformers import AutoTokenizer

    manifest = evaluation.dev_inputs(bundle)
    pins = a.read_json(bundle / "base_model.json")["config_and_tokenizer_sha256"]
    for name, digest in pins.items():
        data.checked(tokenizer / name, digest)
    if any(
        (tokenizer / n).exists()
        for n in ("chat_template.jinja", "chat_template.json", "chat_templates")
    ):
        raise ValueError("Unexpected chat template")
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    upstream = a.load_upstream(bundle)
    gold = a.prediction_rows(bundle / "gold.jsonl", manifest["ids"])
    base = a.prediction_rows(bundle / "base.jsonl", manifest["ids"])
    material = {arm: [] for arm in ARMS}
    audit, queries, local, coverage = [], [], [], []
    for sample in a.rows(bundle / "inputs.jsonl"):
        k = upstream._sample_key(sample)
        if k != sample["_key"] or len(sample["history_info"]) != 199:
            raise ValueError("Unexpected source record")
        pairs = match(sample, gold[k]["reason"], tok)
        coverage.append({"id": k, "references": len(pairs)})
        if not pairs:
            continue
        query = {
            "_key": k,
            "memory": [{"query": q["query"]} for q in gold[k]["memory"]],
        }
        original = upstream._build_prompts(sample, query)
        prefix = "### INTERACTION HISTORY\n" + "\n\n".join(sample["history_info"])
        if (
            len(query["memory"]) != 3
            or fingerprint(original) != manifest["prompt_sha256"][k]
            or not original[1].startswith(prefix)
        ):
            raise ValueError(f"Unmatched baseline {k}")
        prompts = {}
        for arm in ARMS:
            excerpt = (
                HEADER
                + "\n"
                + "\n\n".join(
                    sample["history_info"][i] for i in sorted(p[arm] for p in pairs)
                )
            )
            item = {f: sample[f] for f in ("uid", "_key", "question_info")}
            item["history_info"] = [*sample["history_info"], excerpt]
            prompt = upstream._build_prompts(item, query)
            if prompt != (
                original[0],
                prefix + "\n\n" + excerpt + original[1][len(prefix) :],
            ):
                raise ValueError(f"Prompt differs outside the excerpt: {k}")
            rendered = tok.apply_chat_template(
                upstream.build_messages(*prompt),
                tokenize=False,
                add_generation_prompt=True,
            )
            n = len(tok.encode(rendered, add_special_tokens=False, truncation=False))
            if n + a.EVAL["max_tokens"] > a.EVAL["max_model_len"]:
                raise ValueError(f"Context overflow: {k}, {arm}, {n}")
            prompts[arm] = {"sha256": fingerprint(prompt), "tokens": n}
            material[arm].append(item)
        queries.append(query)
        audit.append({"id": k, "pairs": pairs, "prompts": prompts})
        local.append(
            {"id": k, "gold": gold[k]["diagnosis"], "plain": base[k]["diagnosis"]}
        )
    ids = [r["id"] for r in local]
    if [r["id"] for r in coverage] != manifest["ids"] or len(ids) != 74:
        raise ValueError("Unexpected development cohort")
    for arm in ARMS:
        arm_dir = out / arm
        arm_dir.mkdir()
        shutil.copytree(
            bundle / "upstream",
            arm_dir / "upstream",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        a.write_rows(arm_dir / "inputs.jsonl", material[arm])
        a.write_rows(arm_dir / "queries.jsonl", queries)
        a.write_json(arm_dir / "manifest.json", {"ids": ids})
    a.write_rows(out / "labels.jsonl", local)
    a.write_rows(out / "audit.jsonl", audit)
    a.write_rows(out / "coverage.jsonl", coverage)
    pins = {
        p.relative_to(out).as_posix(): a.digest(p)
        for p in out.rglob("*")
        if p.is_file()
    }
    a.write_json(
        out / "plan.json",
        {
            "ids": ids,
            "bundle": evaluation.BUNDLE,
            "base": a.digest(bundle / "base_model.json"),
            "implementation": a.digest(Path(__file__)),
            "files": pins,
            "baseline_correct": sum(r["plain"] == r["gold"] for r in local),
        },
    )


def validate(packet):
    plan = a.read_json(packet / "plan.json")
    if (
        plan["implementation"] != a.digest(Path(__file__))
        or plan["bundle"] != evaluation.BUNDLE
        or len(set(plan["ids"])) != 74
    ):
        raise ValueError("Unexpected protocol")
    for path, sha in plan["files"].items():
        data.checked(packet / path, sha)
    return plan


def prediction(arm, n):
    return Path(arm) / a.BASE_NAME / f"official_{n}.jsonl"


def read_predictions(folder, binding, ids):
    receipt = a.read_json(folder / "generation.json")
    if receipt != {
        **binding,
        "predictions": {
            arm: a.digest(folder / prediction(arm, len(ids))) for arm in ARMS
        },
    }:
        raise ValueError("Completed predictions changed")
    if binding != a.read_json(folder / "settings.json"):
        raise ValueError("Unbound generation")
    predictions = {}
    for arm in ARMS:
        path = folder / prediction(arm, len(ids))
        scale.check_predictions(path, ids, require_valid_smoke=len(ids) == 2)
        predictions[arm] = a.prediction_rows(path, ids)
    return predictions


def run(packet, bundle, model, out, port, phase):
    plan = validate(packet)
    evaluation.dev_inputs(bundle)
    scale.verify_runtime(model, bundle, Path(sys.executable))
    binding = {
        "plan": a.digest(packet / "plan.json"),
        "base": plan["base"],
        "phase": phase,
    }
    ids = plan["ids"][:2] if phase == "smoke" else plan["ids"]
    folder = out / phase
    with a.lock_output(folder):
        if not (folder / "settings.json").exists() and any(
            p.name != ".run.lock" for p in folder.iterdir()
        ):
            raise ValueError("Unbound output")
        a.bind_output(folder, "settings.json", binding)
        if (folder / "generation.json").exists():
            predictions = read_predictions(folder, binding, ids)
            if phase == "smoke":
                a.bind_output(
                    folder,
                    "offline_smoke.json",
                    compare(paired(packet, ids, predictions)),
                )
            return
        if phase == "full":
            smoke = read_predictions(
                out / "smoke", {**binding, "phase": "smoke"}, ids[:2]
            )
            expected = compare(paired(packet, ids[:2], smoke))
            if expected != a.read_json(out / "smoke" / "offline_smoke.json"):
                raise ValueError("Both prompt arms must pass offline smoke scoring")
        for arm in ARMS:
            dest = folder / arm
            dest.mkdir(exist_ok=True)
            path = folder / prediction(arm, len(ids))
            seal = dest / "verified.json"
            if seal.exists():
                data.checked(path, a.read_json(seal)["prediction"])
                continue
            if path.exists():
                evaluation.recover_generation(path, ids)
            elif phase == "full":
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(out / "smoke" / prediction(arm, 2), path)
            scale.infer(
                (packet / arm).resolve(),
                model.resolve(),
                dest.resolve(),
                Path(sys.executable),
                port,
                tests="queries.jsonl",
                include_base=True,
                base_only=True,
                run_sizes=(len(ids),),
                require_valid_smoke=phase == "smoke",
            )
            a.write_json(seal, {"prediction": a.digest(path)})
        a.write_json(
            folder / "generation.json",
            {
                **binding,
                "predictions": {
                    arm: a.digest(folder / prediction(arm, len(ids))) for arm in ARMS
                },
            },
        )
        if phase == "smoke":
            predictions = read_predictions(folder, binding, ids)
            a.write_json(
                folder / "offline_smoke.json", compare(paired(packet, ids, predictions))
            )


def compare(rows):
    def correct(row, arm):
        return row[arm] == row["gold"]

    report = {
        "rows": len(rows),
        "judge_calls": 0,
        "correct": {
            arm: sum(correct(r, arm) for r in rows) for arm in ("plain", *ARMS)
        },
    }
    for arm in ("plain", "other"):
        report["cited_vs_" + arm] = {
            "fixed": sum(correct(r, "cited") and not correct(r, arm) for r in rows),
            "lost": sum(correct(r, arm) and not correct(r, "cited") for r in rows),
        }
    return report


def paired(packet, ids, predictions):
    rows = list(a.rows(packet / "labels.jsonl"))[: len(ids)]
    if [r["id"] for r in rows] != ids:
        raise ValueError("Labels out of order")
    for arm in ARMS:
        for r in rows:
            r[arm] = predictions[arm][r["id"]]["diagnosis"]
    return rows


def score(packet, generated, out):
    plan = validate(packet)
    ids = plan["ids"]
    binding = {
        "plan": a.digest(packet / "plan.json"),
        "base": plan["base"],
        "phase": "full",
    }
    rows = paired(packet, ids, read_predictions(generated / "full", binding, ids))
    out.mkdir(parents=True, exist_ok=False)
    a.write_rows(out / "paired.jsonl", rows)
    report = compare(rows)
    close = {
        r["id"]
        for r in a.rows(packet / "audit.jsonl")
        if all(p["close"] for p in r["pairs"])
    }
    report["all_pairs_close"] = compare([r for r in rows if r["id"] in close])
    a.write_json(out / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, keys in (
        ("prepare", ("bundle", "tokenizer", "out")),
        ("run", ("packet", "bundle", "model", "out")),
        ("score", ("packet", "generated", "out")),
    ):
        command = sub.add_parser(name)
        for key in keys:
            command.add_argument("--" + key, type=Path, required=True)
        if name == "run":
            command.add_argument("--port", type=int, default=18154)
            command.add_argument("--phase", choices=("smoke", "full"), required=True)
    args = vars(parser.parse_args())
    cmd = args.pop("cmd")
    if cmd in ("prepare", "run") and os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0 before starting Python")
    if cmd == "prepare":
        out = args.pop("out").resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            raise FileExistsError(out)
        with TemporaryDirectory(dir=out.parent) as tmp:
            staged = Path(tmp) / "packet"
            staged.mkdir()
            prepare(args["bundle"].resolve(), args["tokenizer"], staged)
            staged.rename(out)
    else:
        {"run": run, "score": score}[cmd](**args)


if __name__ == "__main__":
    main()
