"""Score cached single-tutor and new team outputs using one official judge configuration."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.build_pa_opsd_gold_split import question_group
from scripts.experiments.teacher_team import official_team as team

archive = team.archive


def macro(matrix):
    den = matrix.sum(axis=-1) + matrix.sum(axis=-2)
    hits = 2 * np.diagonal(matrix, axis1=-2, axis2=-1)
    return np.divide(hits, den, out=np.zeros_like(den, dtype=float), where=den > 0).sum(
        -1
    ) / (den > 0).sum(-1)


def paired(ids, questions, gold, metrics, predictions):
    groups = {qid: i for i, qid in enumerate(sorted(set(questions.values())))}
    labels = sorted(
        {
            row[field]
            for arm in metrics
            for row in arm.values()
            for field in ("diagnosis_gold", "diagnosis_pred")
        }
    )
    counts = np.zeros((2, len(groups), len(labels), len(labels)), dtype=int)
    rows = []
    changes = Counter()
    for key in ids:
        a, b = (arm[key] for arm in metrics)
        for i, result in enumerate((a, b)):
            g, p = result["diagnosis_gold"], result["diagnosis_pred"]
            if (
                g != gold[key]["diagnosis"].strip()
                or p != predictions[i][key]["diagnosis"].strip()
            ):
                raise ValueError(f"Score and prediction disagree: {key}")
            counts[i, groups[questions[key]], labels.index(g), labels.index(p)] += 1
        state = (bool(a["diagnosis_correct"]), bool(b["diagnosis_correct"]))
        changes[state] += 1
        rows.append(
            {
                "_key": key,
                "qid": questions[key],
                "gold": g,
                "base": a["diagnosis_pred"],
                "team": b["diagnosis_pred"],
                "base_correct": state[0],
                "team_correct": state[1],
            }
        )
    n = len(groups)
    draws = np.random.default_rng(20261202).multinomial(
        n, np.full(n, 1 / n), size=10000
    )
    intervals = [macro(np.einsum("ig,gkl->ikl", draws, mat)) for mat in counts]
    raw = macro(counts.sum(axis=1))
    return rows, {
        "macro_f1": raw.tolist(),
        "team_minus_base": float(raw[1] - raw[0]),
        "ci95": np.quantile(intervals[1] - intervals[0], [0.025, 0.975]).tolist(),
        "clusters": n,
        "wrong_to_right": changes[False, True],
        "right_to_wrong": changes[True, False],
        "both_correct": changes[True, True],
        "both_wrong": changes[False, False],
    }


def score(bundle, generation, out):
    bundle = bundle.resolve()
    manifest = team.protocol.dev_inputs(bundle)
    receipt = archive.read_json(generation / "receipt.json")
    settings = archive.read_json(
        team.data.checked(generation / "settings.json", receipt["settings"])
    )
    team_pred = team.data.checked(generation / "team.jsonl", receipt["prediction"])
    team.data.checked(generation / "turns.jsonl", receipt["trace"])
    if (
        settings["bundle"] != team.protocol.BUNDLE
        or settings["base"] != archive.BASE_NAME
    ):
        raise ValueError("Unexpected generation configuration")
    smoke = settings["smoke"]
    inputs, annotations, hashes = team.samples(bundle, manifest, smoke)
    ids = settings["ids"]
    if (
        hashes != settings["prompt_sha256"]
        or len(set(ids)) != len(hashes)
        or set(ids) != set(hashes)
        or receipt["samples"] != len(ids)
    ):
        raise ValueError("Unexpected cohort or prompt provenance")
    provider = team.protocol.judge_provider()
    with archive.lock_output(out):
        archive.bind_output(
            out,
            "pair.json",
            {
                "generation": archive.digest(generation / "receipt.json"),
                "judge": provider.model,
                "url": provider.url,
            },
        )
        if smoke:
            gold_path = out / "smoke_gold.jsonl"
            archive.write_rows(gold_path, annotations)
            team.protocol.score_predictions(
                bundle,
                team_pred,
                out / "team",
                receipt["settings"],
                ids,
                gold_path=gold_path,
            )
            return
        metrics, predictions, summaries = [], [], []
        for name, path in (("base", bundle / "base.jsonl"), ("team", team_pred)):
            dst = out / name
            team.protocol.score_predictions(
                bundle, path, dst, archive.digest(path), ids
            )
            metrics.append(archive.prediction_rows(dst / "official.metrics.jsonl", ids))
            predictions.append(archive.prediction_rows(path, ids))
            summaries.append(archive.read_json(dst / "official_summary.json"))
        versions = [
            archive.read_json(out / arm / "judge_version.json")["response_model"]
            for arm in ("base", "team")
        ]
        if all(versions) and versions[0] != versions[1]:
            raise ValueError("The judge returned different model IDs for base and team")
        questions = {r["_key"]: question_group(r["question_info"])[0] for r in inputs}
        rows, result = paired(
            ids, questions, archive.index(annotations, "_key"), metrics, predictions
        )
        for f1, summary in zip(result["macro_f1"], summaries, strict=True):
            if abs(f1 - summary["diagnosis_macro_f1"]) > 0.00051:
                raise ValueError(
                    "Offline paired statistic differs from official summary"
                )
        archive.write_rows(out / "paired.jsonl", rows)
        archive.write_json(
            out / "comparison.json",
            {"paired": result, "base": summaries[0], "team": summaries[1]},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bundle", "generation", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    score(**vars(parser.parse_args()))
