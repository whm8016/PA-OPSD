"""Score both Gold scale arms using one shared, persistent DK allowance."""

import argparse
import json
import tarfile
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean

import httpx
from openai import APIError, OpenAI

from scripts.build_pa_opsd_gold_split import question_group
from scripts.experiments.action_distillation.analyze import DIMENSIONS, pair
from scripts.experiments.diagnosis_probe import (
    baseline_judge,
    baseline_summary,
    offline,
)
from scripts.experiments.gold_evidence_first import repartition
from scripts.experiments.gold_evidence_first.scale import ARMS, ROOT, UPSTREAM, digest
from scripts.experiments.longtutor_reeval.judge_provider import historical_direct_key
from scripts.experiments.longtutor_reeval import run as official
from scripts.experiments.training_free_memory import judge_retrieval as billing

RUN = ROOT / "outputs/pa_opsd/gold_sft_scale_20261129"
CAP = 3_000_000


def verified_archive(run, *, new_split=False):
    archive = run / "gpu_results.tar.gz"
    proof = official.read_json(run / "backup_receipt.json")
    if not proof["verified_local"] or proof["driver_exit"] != 0 or digest(archive) != proof["archive_sha256"]:
        raise ValueError("GPU archive has not passed local verification")
    results = run / "results"
    if not results.exists():
        with tarfile.open(archive) as source:
            source.extractall(run, filter="data")
    complete = official.read_json(results / "complete.json")
    arms, count = tuple(ARMS), 140
    if new_split:
        arms, count = repartition.ARMS, repartition.BLIND_SIZE
        if complete["bundle"] != digest(run / "bundle/manifest.json"):
            raise ValueError("Archived blind predictions use another split manifest")
        complete = complete["arms"]
    predictions = {}
    for arm in arms:
        path = results / arm / f"official_{count}.jsonl"
        adapter = run / "bundle/adapters/gold420" if new_split and arm == "gold420" else results / arm
        if digest(path) != complete[arm]["predictions"] or any(
            digest(adapter / name) != expected for name, expected in complete[arm]["adapter"].items()
        ):
            raise ValueError(f"Archived predictions or adapter differ for {arm}")
        predictions[arm] = path
    return predictions


def diagnosis_summary(folder, gold_path, grader, ids, predictions, clusters):
    gold = official.prediction_rows(gold_path, ids)
    labels = [gold[key]["diagnosis"] for key in ids]
    reports, labels_by_arm = {}, []
    exact_by_arm = {}
    expected_memory = {key: grader._extract_memory_items(gold[key]) for key in ids}
    if any(len(items) != 3 or any(not item["answer"] for item in items) for items in expected_memory.values()):
        raise ValueError("Each Gold evaluation row must have three nonempty memory answers")
    for arm, path in predictions.items():
        current, empty = baseline_summary.generated_predictions(path, ids, grader)
        reports[arm] = {**offline.summary(labels, current), "empty_diagnosis": empty}
        labels_by_arm.append(current)
        indexed = official.prediction_rows(path, ids)
        exact_by_arm[arm] = {}
        for key in ids:
            items = grader._extract_memory_items(indexed[key])
            exact_by_arm[arm][key] = [
                int(i < len(items) and grader._exact_match_memory(expected, items[i]))
                for i, expected in enumerate(expected_memory[key])
            ]
    reports["paired_delta"] = baseline_summary.paired_delta(clusters, labels, *labels_by_arm)
    official.write_json(folder / "diagnosis_offline.json", reports)
    exact_metrics = {}
    for i in range(3):
        values = {arm: [items[key][i] for key in ids] for arm, items in exact_by_arm.items()}
        exact_metrics[f"Q{i + 1}"] = {
            "correct": {arm: sum(matches) for arm, matches in values.items()},
            "total_per_arm": len(ids),
            "paired": pair(*values.values(), clusters),
        }
    official.write_json(folder / "memory_exact_offline.json", {
        "method": "offline exact-answer matches, no semantic judge", "metrics": exact_metrics,
    })


def score(grader, client, pred, bundle, metrics, model, *, gold_path=None, count=140, stop_on_transport_error=True):
    import openai_helper

    if Path(openai_helper.__file__).parent != bundle / "upstream":
        raise ValueError("Unexpected LongTutor helper")
    create = client.chat.completions.create
    gold_path = gold_path or (bundle / "gold.jsonl")

    def call(**kwargs):
        kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
        if not stop_on_transport_error:
            return create(**kwargs)
        try:
            result = create(**kwargs)
        except (APIError, httpx.HTTPError) as error:
            billing.stop(f"DK request stopped: {type(error).__name__}")
        if (not result.choices or result.choices[0].message is None
                or result.choices[0].finish_reason in ("insufficient_system_resource", "aborted")):
            billing.stop("DK returned no usable response")
        return result

    original_helper = openai_helper._get_openai_client
    client.chat.completions.create = call
    openai_helper._get_openai_client = lambda *_: client
    try:
        with metrics.with_suffix(".log").open("a+", encoding="utf-8", buffering=1) as log:
            log.seek(0, 2)
            start = log.tell()
            with redirect_stdout(log):
                status = grader.main([
                    "--pred", str(pred), "--gold", str(gold_path), "--out", str(metrics),
                    "--model", model, "--temperature", "0", "--workers", "4", "--limit", str(count),
                ])
            if status != 0:
                raise RuntimeError(f"LongTutor scorer exited {status} for {pred}")
            log.seek(start)
            stdout = log.read()
        _, marker, summary = stdout.rpartition("\n{")
        if not marker:
            raise ValueError("The official LongTutor summary was not found in its output")
        return json.loads("{" + summary)
    finally:
        client.chat.completions.create = create
        openai_helper._get_openai_client = original_helper


def paired_report(folder, ids, clusters, scores, summaries, meter, ledger, scope):
    arms = tuple(scores)
    fields = {arm: {} for arm in arms}
    worker_errors = {}
    for arm, path in scores.items():
        indexed = official.prediction_rows(path, ids)
        worker_errors[arm] = [
            key for key, row in indexed.items()
            if (row.get("content_reason") or "").startswith("worker_error:")
        ]
        for key, row in indexed.items():
            content = row["content_scores"]
            fields[arm][key] = {
                **{f"Q{i}": int(value) for i, value in enumerate(row["memory_correct"], 1)},
                "diagnosis": int(row["diagnosis_correct"]),
                **(content or {}),
                "teaching_four": mean(content[name] for name in DIMENSIONS) if content else None,
            }
    report = {}
    for metric in ("Q1", "Q2", "Q3", "diagnosis", "teaching_four", *DIMENSIONS, "overall_score"):
        indices = [i for i, key in enumerate(ids) if all(fields[arm][key].get(metric) is not None for arm in arms)]
        if indices:
            left, right = ([fields[arm][ids[i]][metric] for i in indices] for arm in arms)
            report[metric] = {"paired_n": len(indices), arms[0]: mean(left), arms[1]: mean(right),
                              **pair(left, right, [clusters[i] for i in indices])}
    official.write_rows(folder / "paired.jsonl", (
        {"sample_id": key, "qid": cluster, **{arm: fields[arm][key] for arm in arms}}
        for key, cluster in zip(ids, clusters, strict=True)
    ))
    events = billing.rows(ledger) if ledger.exists() else []
    official.write_json(folder / "summary.json", {
        "scope": scope, "metrics": report, "upstream_commit": UPSTREAM,
        "official": summaries, "worker_errors": worker_errors,
        "score_sha256": {arm: digest(path) for arm, path in scores.items()},
        "estimated_yuan": sum(item.get("estimate_microyuan", 0) for item in events) / 1e6,
        "upper_yuan": (meter.spent + sum(meter.pending.values())) / 1e6,
        "model_response_versions": dict(Counter(item.get("model") for item in events if item["type"] == "settle")),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--repartition", action="store_true", help="Use the approved 800/200 Gold split.")
    args = parser.parse_args()
    api_key = None if args.offline_only else historical_direct_key()
    run, arms, count, cap, scope = RUN, tuple(ARMS), 140, CAP, "frozen development 140"
    if args.repartition:
        run, arms, count, cap, scope = (
            repartition.OUTPUT, repartition.ARMS, repartition.BLIND_SIZE, 5_000_000, "frozen blind 200"
        )
    bundle = run / "bundle/official"
    manifest = official.read_json(bundle / "manifest.json")
    gold_path = bundle / "gold.jsonl"
    hashes = manifest.get("files")
    if args.repartition:
        split = official.read_json(run / "bundle/manifest.json")
        gold_path = run / "blind_gold.jsonl"
        if manifest["ids"] != split["blind_ids"] or digest(gold_path) != split["blind_gold_sha256"]:
            raise ValueError("Blind Gold annotation input differs from frozen split")
        hashes = {name.removeprefix("official/"): sha for name, sha in split["files"].items()
                  if name.startswith("official/")}
    for name in ("inputs.jsonl", "upstream/openai_helper.py", "upstream/compute_ai_tutor_eval_metrics.py"):
        if digest(bundle / name) != hashes[name]:
            raise ValueError(f"Official input changed: {name}")
    if not args.repartition and digest(gold_path) != hashes["gold.jsonl"]:
        raise ValueError("Original development annotations changed")
    ids = manifest["ids"]
    if (len(ids) != count or len(set(ids)) != count or manifest["upstream_commit"] != UPSTREAM
            or digest(bundle / "upstream/compute_ai_tutor_eval_metrics.py") != billing.SCORER_SHA):
        raise ValueError("Unexpected official evaluation protocol")
    inputs = official.prediction_rows(bundle / "inputs.jsonl", ids)
    clusters = [question_group(inputs[key]["question_info"])[0] for key in ids]
    folder = run / "official_dk"
    with official.lock_output(folder):
        predictions = verified_archive(run, new_split=args.repartition)
        grader = official.scorer_module(bundle)
        diagnosis_summary(folder, gold_path, grader, ids, predictions, clusters)
        if args.offline_only:
            return

        binding = {
            "predictions": {arm: digest(path) for arm, path in predictions.items()},
            "gold": digest(gold_path), "judge": billing.MODEL, "upstream": UPSTREAM,
            "scorer": billing.SCORER_SHA, "temperature": 0, "thinking": "provider_default",
            "workers": 4, "wire_token_cap_key": "max_tokens", "combined_limit_microyuan": cap,
        }
        scores = {arm: folder / f"{arm}.metrics.jsonl" for arm in arms}
        ledger = folder / "usage.jsonl"
        marker = folder / "binding.json"
        if marker.exists():
            if official.read_json(marker) != binding or not ledger.exists():
                raise ValueError("The archived DK request binding or shared ledger changed")
        elif ledger.exists() or any(path.exists() for path in scores.values()):
            raise ValueError("Unbound score or ledger")
        else:
            ledger.touch()
            official.write_json(marker, binding)

        meter = baseline_judge.BaselineMeter(ledger, cap_microyuan=cap)
        summaries = {}
        for arm, path in scores.items():
            if path.exists():
                official.recover_prediction_tail(path)
                official.prediction_rows(path, ids, complete=False)
                if path.stat().st_size and not ledger.stat().st_size:
                    raise ValueError("Recorded grades without usage ledger")
            with OpenAI(
                base_url="https://api.deepseek.com", api_key=api_key,
                max_retries=0, http_client=httpx.Client(timeout=90, event_hooks={
                    "request": [meter.request], "response": [meter.response],
                }),
            ) as client:
                summary = score(grader, client, predictions[arm], bundle, path, billing.MODEL,
                                gold_path=gold_path, count=count)
            if summary["samples"] != len(ids) or summary["missing_gold"]:
                raise ValueError(f"Unexpected official score coverage for {arm}")
            official.prediction_rows(path, ids)
            summaries[arm] = summary
        paired_report(folder, ids, clusters, scores, summaries, meter, ledger, scope)


if __name__ == "__main__":
    main()
