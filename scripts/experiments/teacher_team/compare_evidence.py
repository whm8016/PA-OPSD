"""Paired official diagnosis scores and mechanism traces for S, I and optional I0."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from scripts.build_pa_opsd_gold_split import question_group
from scripts.experiments.teacher_team import score_official_team as scoring

team = scoring.team
archive = team.archive


def mechanism(trace, predictions, gold, inputs, arm):
    counts = Counter()
    finals = {}
    attempts = defaultdict(set)
    windows = {}
    for event in archive.rows(trace):
        key, attempt = event["key"], event["attempt"]
        attempts[key].add(attempt)
        counts["model_calls"] += int(event["request_sent"])
        counts["backend_errors"] += int("error_type" in event and event["request_sent"])
        counts["preflight_errors"] += int(not event["request_sent"])
        used = event.get("usage") or {}
        for field in ("prompt_tokens", "completion_tokens"):
            if isinstance(used.get(field), int):
                counts[field] += used[field]
            else:
                counts["missing_" + field] += int(event["request_sent"])
        start, end = event["started_at"], event["started_at"] + event["seconds"]
        lo, hi = windows.get((key, attempt), (start, end))
        windows[key, attempt] = min(lo, start), max(hi, end)
        if event["stage"] == 3 and "text" in event:
            finals[key] = event
    if set(finals) != set(predictions):
        raise ValueError("Missing verdict traces")
    counts["attempt_seconds_sum"] = sum(hi - lo for lo, hi in windows.values())
    counts["extra_attempts"] = sum(len(a) - 1 for a in attempts.values())
    details, review = [], []
    for key, final in finals.items():
        a, b = final["draft_pair"]
        refs_a, refs_b = final["fact_checks"]
        cited_a = {r["pos"] for r in refs_a}
        novel = sorted(
            {r["pos"] for r in refs_b if r["status"] == "verified"} - cited_a
        )
        truth = gold[key]["diagnosis"]
        correct = predictions[key]["diagnosis"] == truth
        counts["samples"] += 1
        counts["blank_predictions"] += int(not predictions[key]["diagnosis"])
        counts["usable_A"] += int(a is not None)
        counts["usable_B"] += int(b is not None)
        counts["both_unusable"] += int(not a and not b)
        counts["B_new_verified"] += bool(novel)
        if a and b and a["first"] != b["first"]:
            counts["disagreement"] += 1
            counts["A_wrong_final_right"] += a["first"] != truth and correct
            counts["A_right_final_wrong"] += a["first"] == truth and not correct
            counts["both_wrong_final_right"] += (
                truth not in (a["first"], b["first"]) and correct
            )
        for group in (refs_a, refs_b):
            counts.update("ref_" + r["status"] for r in group)
        for pos in novel:
            ref = next(
                r
                for r, fact in zip(b["refs"], refs_b, strict=True)
                if fact["pos"] == pos and fact["status"] == "verified"
            )
            blind_id = hashlib.sha256(f"{arm}|{key}|{pos}".encode()).hexdigest()[:24]
            history = inputs[key]["history_info"][-200:]
            review.append(
                {
                    "id": blind_id,
                    "question": inputs[key]["question_info"],
                    "history": history,
                    "pos": pos,
                    "candidates": sorted((b["first"], b["alternative"])),
                    "claim": ref["claim"],
                    "distinction": b["distinction"],
                    "discriminates": None,
                }
            )
        details.append(
            {
                "_key": key,
                "arm": arm,
                "A": a and a["first"],
                "B": b and b["first"],
                "final": predictions[key]["diagnosis"],
                "gold": truth,
                "new_verified_positions": novel,
            }
        )
    counts["B_new_verified_rate"] = counts["B_new_verified"] / len(predictions)
    return counts, details, review


def compare(bundle, runs, scores, out):
    manifest = team.protocol.dev_inputs(bundle)
    if (scores is not None and runs.keys() != scores.keys()) or set(runs) not in (
        {"sequential", "independent"},
        {"sequential", "independent", "replay"},
    ):
        raise ValueError(
            "Supply matching generation and official scoring directories for each arm"
        )
    scope, arms, provenance, judges = None, {}, {}, set()
    judge_routes = set()
    for arm, directory in runs.items():
        receipt = archive.read_json(directory / "receipt.json")
        config = archive.read_json(
            team.data.checked(directory / "settings.json", receipt["settings"])
        )
        pred = team.data.checked(directory / "team.jsonl", receipt["prediction"])
        trace = team.data.checked(directory / "turns.jsonl", receipt["trace"])
        common = {
            k: config[k]
            for k in (
                "ids",
                "base",
                "bundle",
                "code",
                "protocol_code",
                "parser_code",
                "prompt_sha256",
                "smoke",
                "generation",
                "draft_tokens",
                "service_version",
            )
        }
        if (
            config["evidence_mode"] != arm
            or config["bundle"] != team.protocol.BUNDLE
            or config["base"] != archive.BASE_NAME
            or scope is not None
            and common != scope
        ):
            raise ValueError("Different generation protocol or unexpected arm")
        scope = common
        ids = scope["ids"]
        if len(ids) != len(set(ids)) or receipt["samples"] != len(ids):
            raise ValueError("Incomplete generation denominator")
        if scores is None:
            arms[arm] = (archive.prediction_rows(pred, ids), None, None, trace)
            provenance[arm] = {
                "receipt": archive.digest(directory / "receipt.json"),
                "trace": receipt["trace"],
                "source": config.get("source_trace"),
                "method": "offline_exact",
            }
            continue
        folder = scores[arm]
        identity = archive.read_json(folder / "pair.json")
        scored = folder / "team"
        scorer = archive.read_json(scored / "settings.json")
        if (
            identity
            != {
                "generation": archive.digest(directory / "receipt.json"),
                "judge": scorer["model"],
                "url": scorer["base_url"],
            }
            or scorer["pred"] != receipt["prediction"]
            or not scorer["model"]
            or not scorer["base_url"]
            or scorer["bundle"] != scope["bundle"]
            or scorer["scorer"]
            != manifest["files"]["upstream/compute_ai_tutor_eval_metrics.py"]
            or scorer["gold"]
            != archive.digest(
                folder / "smoke_gold.jsonl" if scope["smoke"] else bundle / "gold.jsonl"
            )
        ):
            raise ValueError("Official score inputs do not match this arm")
        judge_routes.add((identity["judge"], identity["url"]))
        version = archive.read_json(scored / "judge_version.json")["response_model"]
        if version:
            judges.add(version)
        ids = scope["ids"]
        summaries = archive.read_json(scored / "official_summary.json")
        if (
            summaries["samples"] != len(ids)
            or summaries["missing_gold"]
            or receipt["samples"] != len(ids)
        ):
            raise ValueError("Incomplete official denominator")
        arms[arm] = (
            archive.prediction_rows(pred, ids),
            archive.prediction_rows(scored / "official.metrics.jsonl", ids),
            summaries,
            trace,
        )
        provenance[arm] = {
            "receipt": identity["generation"],
            "trace": receipt["trace"],
            "source": config.get("source_trace"),
            "metrics": archive.digest(scored / "official.metrics.jsonl"),
            "summary": archive.digest(scored / "official_summary.json"),
        }
    if (
        len(judges) > 1
        or len(judge_routes) > 1
        or "replay" in runs
        and provenance["replay"]["source"] != provenance["independent"]["trace"]
    ):
        raise ValueError("Judge version or independent replay provenance differs")
    inputs, annotations, hashes = team.samples(bundle, manifest, scope["smoke"])
    if scope["prompt_sha256"] != hashes or set(ids) != set(hashes):
        raise ValueError("Unexpected prompt fingerprints")
    official = archive.load_upstream(bundle.resolve())
    inputs = {official._sample_key(r): r for r in inputs}
    gold = archive.index(annotations, "_key")
    if scores is None:
        for arm, (pred, _, _, trace) in list(arms.items()):
            labels = {
                k: {
                    "diagnosis_gold": gold[k]["diagnosis"].strip(),
                    "diagnosis_pred": pred[k]["diagnosis"].strip(),
                    "diagnosis_correct": bool(pred[k]["diagnosis"].strip())
                    and pred[k]["diagnosis"].strip() == gold[k]["diagnosis"].strip(),
                }
                for k in ids
            }
            summary = {
                "samples": len(ids),
                "exact_correct": sum(r["diagnosis_correct"] for r in labels.values()),
            }
            arms[arm] = (pred, labels, summary, trace)
    questions = {
        k: question_group(row["question_info"])[0] for k, row in inputs.items()
    }
    results, mechanisms, records, reviews, all_pairs = {}, {}, [], [], []
    for arm, (pred, _, _, trace) in arms.items():
        counts, rows, blind = mechanism(trace, pred, gold, inputs, arm)
        mechanisms[arm] = counts
        records.extend(rows)
        if arm != "replay":
            reviews.extend(blind)
    for reference in ("sequential", "replay"):
        if reference not in arms:
            continue
        a, b = arms[reference], arms["independent"]
        rows, delta = scoring.paired(ids, questions, gold, [a[1], b[1]], [a[0], b[0]])
        for f1, arm in zip(delta["macro_f1"], (a, b), strict=True):
            if scores is not None and abs(f1 - arm[2]["diagnosis_macro_f1"]) > 0.00051:
                raise ValueError("Paired F1 differs from official summary")
        label = "independent_minus_" + reference
        for row in rows:
            all_pairs.append(
                {
                    "contrast": label,
                    "_key": row["_key"],
                    "qid": row["qid"],
                    "gold": row["gold"],
                    "reference_arm": reference,
                    "reference_prediction": row["base"],
                    "independent_prediction": row["team"],
                    "reference_correct": row["base_correct"],
                    "independent_correct": row["team_correct"],
                }
            )
        delta["difference"] = delta.pop("team_minus_base")
        results[label] = delta
    with archive.lock_output(out):
        archive.bind_output(out, "sources.json", provenance)
        archive.write_rows(out / "paired.jsonl", all_pairs)
        archive.write_rows(out / "mechanism.jsonl", records)
        archive.write_rows(
            out / "blind_review.jsonl", sorted(reviews, key=lambda r: r["id"])
        )
        archive.write_json(
            out / "comparison.json",
            {
                "contrasts": results,
                "mechanism": mechanisms,
                "scoring_method": "offline_exact" if scores is None else "official",
                "summaries": {k: v[2] for k, v in arms.items()},
                "judge_response": sorted(judges),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnosis-only",
        action="store_true",
        help="Offline exact-label comparison, with no judge calls",
    )
    for name in (
        "bundle",
        "out",
        "sequential",
        "independent",
        "replay",
        "sequential_score",
        "independent_score",
        "replay_score",
    ):
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=Path,
            required=name in ("bundle", "out", "sequential", "independent"),
        )
    args = vars(parser.parse_args())
    scores = {k: args[k + "_score"] for k in team.evidence.MODES if args[k + "_score"]}
    if args["diagnosis_only"] and scores:
        parser.error("--diagnosis-only does not take official score folders")
    compare(
        args["bundle"],
        {k: args[k] for k in team.evidence.MODES if args[k]},
        None if args["diagnosis_only"] else scores,
        args["out"],
    )
