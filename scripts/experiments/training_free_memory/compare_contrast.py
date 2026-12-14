"""Assemble the three frozen Gold-dev arms and audit Evidence and Diagnosis without API calls."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from . import judge_retrieval as prior
from . import prepare as p


def indexed(path):
    return p.index(p.rows(path), "_key")


def macro_f1(pairs):
    actual, predicted = map(Counter, zip(*pairs))
    correct = Counter(a for a, b in pairs if a == b)
    labels = actual.keys() | predicted.keys()
    return sum(2 * correct[t] / (actual[t] + predicted[t]) for t in labels) / len(
        labels
    )


def compare(prepared, returned, output):
    if output.exists():
        raise FileExistsError(f"Use a fresh comparison directory: {output}")
    p.load_upstream(p.BUNDLE)
    import compute_ai_tutor_eval_metrics as official

    base_dir = p.BUNDLE.parent
    frozen = p.read_json(prepared / "manifest.json")
    ids = frozen["ids"]
    wanted = set(ids)
    if len(ids) != len(wanted) or len(ids) != 140:
        raise ValueError("Expected 140 distinct development cases")
    gold = indexed(p.BUNDLE / "gold.jsonl")
    inputs = p.read_json(p.BUNDLE / "manifest.json")
    for name in (
        "base.jsonl",
        "gold.jsonl",
        "upstream/compute_ai_tutor_eval_metrics.py",
    ):
        if p.digest(p.BUNDLE / name) != inputs["files"][name]:
            raise ValueError(f"Changed archive: {name}")
    if p.digest(prepared / "routing.jsonl") != frozen["routing_sha256"]:
        raise ValueError("Changed per-case routing")
    routes = indexed(prepared / "routing.jsonl")
    if set(routes) != wanted or set(gold) != wanted:
        raise ValueError("Gold or routing differs from the frozen split")
    run_hashes = {
        name: sha
        for sha, name in (
            ln.split()
            for ln in (returned / "predictions.sha256").read_text().splitlines()
        )
    }
    service = p.read_json(returned / "service.json")
    for name, sha in run_hashes.items():
        if p.digest(returned / name) != sha:
            raise ValueError(f"Changed GPU archive file: {name}")
    run = dict(
        line.split("\t", 1) for line in (returned / "run.tsv").read_text().splitlines()
    )
    expected_run = {
        "subset": "full",
        "model": frozen["base_model"],
        "temperature": str(frozen["inference"]["temperature"]),
        "max_tokens": str(frozen["inference"]["max_tokens"]),
        "python_hash_seed": "0",
        "workers": str(frozen["workers"]),
        "manifest_sha256": p.digest(prepared / "manifest.json"),
    }
    if (
        any(run.get(k) != v for k, v in expected_run.items())
        or service["manifest_sha256"] != p.digest(prepared / "manifest.json")
        or service["base_revision"] != frozen["base_revision"]
        or service["vllm_version"] != frozen["vllm_version"]
        or any(service[k] != frozen["inference"][k] for k in ("dtype", "max_model_len"))
        or set(service["roots"]) != {frozen["base_model"]}
    ):
        raise ValueError("Unexpected GPU service receipt")
    cache = defaultdict(set)
    files = {}
    baseline = indexed(p.BUNDLE / "base.jsonl")
    predictions = {"full_history": baseline}
    baseline_scores = indexed(base_dir / "base.metrics.jsonl")
    historical = {}
    archived_temporal_scores = {}
    archive = p.ROOT / "outputs/pa_opsd/proposal_evidence_20261127/dk"

    def items(record):
        memory = official._extract_memory_items(record)
        return (memory + [{"query": "", "answer": ""}] * 3)[:3]

    def pairs(pred, target):
        for label, g, v in zip(official.MEM_TYPES, items(target), items(pred)):
            yield (label, g["query"], g["answer"], v["answer"])
        yield (
            "diagnosis",
            "Choose the correct diagnosis label.",
            official._norm_text(target.get("diagnosis")),
            official._norm_text(pred.get("diagnosis")),
        )

    for arm in ("full_history", "temporal", "rag", "archived_sft"):
        if arm in ("full_history", "archived_sft"):
            predpath, scorepath = (
                p.BUNDLE / "base.jsonl"
                if arm == "full_history"
                else base_dir / "sft.jsonl",
                base_dir
                / (
                    "base.metrics.jsonl"
                    if arm == "full_history"
                    else "sft.metrics.jsonl"
                ),
            )
            binding = p.read_json(base_dir / "judge_settings.json")
            source_arm = "base" if arm == "full_history" else "sft"
            score_binding = p.read_json(base_dir / f"{source_arm}.score_input.json")
            report = p.read_json(base_dir / "official_comparison.json")
            if (
                score_binding["pred_sha256"] != p.digest(predpath)
                or report["arms"][source_arm]["metrics_sha256"] != p.digest(scorepath)
                or score_binding["settings_sha256"]
                != p.digest(base_dir / "judge_settings.json")
                or binding["scorer_sha256"] != prior.SCORER_SHA
                or binding["judge"] != prior.MODEL
            ):
                raise ValueError("Baseline score binding mismatch")
        else:
            predpath, scorepath = (
                prior.PREDICTIONS / f"{arm}.jsonl",
                archive / f"{arm}.metrics.jsonl",
            )
            binding = p.read_json(archive / f"{arm}.binding.json")
            if (
                binding["pred"] != p.digest(predpath)
                or binding["gold"] != p.digest(p.BUNDLE / "gold.jsonl")
                or binding["judge"] != prior.MODEL
                or binding["scorer"] != prior.SCORER_SHA
                or (
                    arm == "temporal"
                    and binding["pred"] != frozen["archived_predictions_sha256"]
                )
            ):
                raise ValueError("Retrieved-history score binding mismatch")
        pred, scores = indexed(predpath), indexed(scorepath)
        if set(pred) != wanted or set(scores) != wanted:
            raise ValueError("Archived scoring is incomplete")
        files[arm] = {"predictions": p.digest(predpath), "scores": p.digest(scorepath)}
        if arm == "temporal":
            historical = pred
            archived_temporal_scores = scores
        for k in ids:
            if scores[k]["diagnosis_pred"] != official._norm_text(
                pred[k].get("diagnosis")
            ) or scores[k]["diagnosis_gold"] != official._norm_text(
                gold[k].get("diagnosis")
            ):
                raise ValueError(f"Score-to-prediction mismatch for {arm} {k}")
            verdicts = [*scores[k]["memory_correct"], scores[k]["diagnosis_correct"]]
            if len(verdicts) != 4 or any(type(v) is not bool for v in verdicts):
                raise ValueError("Archived verdicts incomplete")
            for request, verdict in zip(pairs(pred[k], gold[k]), verdicts):
                cache[request].add(verdict)
    for arm in ("temporal", "contrast"):
        filename = f"{arm}.jsonl"
        if p.digest(returned / filename) != run_hashes[filename]:
            raise ValueError(f"GPU checksum failed for {arm}")
        generated = indexed(returned / filename)
        if set(generated) != {k for k in ids if routes[k]["source"][arm] == "generate"}:
            raise ValueError(f"Generated keys differ from routing for {arm}")
        complete = {}
        for k in ids:
            source = routes[k]["source"][arm]
            if source == "archived_temporal":
                complete[k] = historical[k]
            elif source == "generate":
                complete[k] = generated[k]
            elif (
                source == "same_sample_temporal"
                and arm == "contrast"
                and routes[k]["prompt_sha256"][arm]
                == routes[k]["prompt_sha256"]["temporal"]
            ):
                complete[k] = predictions["temporal"][k]
            else:
                raise ValueError(f"Unexpected source {source}")
        predictions[arm] = complete
    output.mkdir()
    per_case, missing = [], defaultdict(list)
    summary = {}
    for arm, pred in predictions.items():
        p.write_rows(output / f"{arm}.jsonl", (pred[k] for k in ids))
        diag_labels = []
        scores = []
        for k in ids:
            requests = list(pairs(pred[k], gold[k]))
            diag_labels.append(requests[-1][-2:])
            row = []
            for i, req in enumerate(requests):
                if arm == "full_history":
                    value = (
                        [
                            *baseline_scores[k]["memory_correct"],
                            baseline_scores[k]["diagnosis_correct"],
                        ]
                    )[i]
                elif routes[k]["source"][arm] == "archived_temporal":
                    rec = archived_temporal_scores[k]
                    value = ([*rec["memory_correct"], rec["diagnosis_correct"]])[i]
                elif req[-1] == req[-2] and (i < 3 or req[-1]):
                    value = True
                elif not req[-1].strip():
                    value = False
                elif len(cache.get(req, ())) == 1:
                    value = next(iter(cache[req]))
                else:
                    value = None
                    missing[req].append([arm, k])
                row.append(value)
            per_case.append({"arm": arm, "_key": k, "verdicts": row})
            scores.append(row)
        counts = []
        for col in zip(*scores):
            counts.append(
                {
                    "correct_known": col.count(True),
                    "pending": col.count(None),
                    "total": len(col),
                }
            )
        summary[arm] = {
            "q1_q2_q3_diagnosis": counts,
            "label_matches": sum(a == b and bool(a) for a, b in diag_labels),
            "diagnosis_macro_f1": macro_f1(diag_labels),
            "format_failures": sum(
                str(r.get("reason", "")).startswith("ERROR:") for r in pred.values()
            ),
        }
    p.write_rows(output / "paired_verdicts.jsonl", per_case)
    p.write_rows(
        output / "pending.jsonl",
        ({"judge_input": req, "used_by": uses} for req, uses in missing.items()),
    )
    p.write_json(
        output / "summary.json",
        {
            "official_commit": frozen["upstream_commit"],
            "archived_files": files,
            "arms": summary,
            "unique_pending": len(missing),
            "new_api_calls": 0,
        },
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "returned", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.prepared, args.returned, args.output)
