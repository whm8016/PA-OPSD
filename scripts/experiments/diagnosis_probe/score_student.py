"""Score the two diagnosis-only arms locally against frozen development labels."""
import argparse
import math
from pathlib import Path

from scripts.experiments.diagnosis_probe import baseline_summary, offline
from scripts.experiments.diagnosis_probe.run import LABELS
from scripts.experiments.gold_evidence_first import data


def score(directory):
    dev = data.read_jsonl(offline.SOURCE / data.DEV_PROMPTS)
    refs = {r["sample_id"]: r["target"]["diagnosis"]
            for r in data.read_jsonl(offline.SOURCE / data.DEV_REFERENCES)}
    ids = [r["sample_id"] for r in dev]
    if len(ids) != 140 or len(set(ids)) != 140 or set(ids) != refs.keys():
        raise ValueError("Incomplete development references")
    gold = [refs[k] for k in ids]
    predictions = {}
    for arm in ("gold", "distill"):
        rows = data.read_jsonl(directory / f"{arm}_predictions.jsonl")
        if [r["sample_id"] for r in rows] != ids:
            raise ValueError(f"{arm} development IDs differ")
        for row in rows:
            p = row["probabilities"]
            if (len(p) != 4 or any(v < 0 or not math.isfinite(v) for v in p)
                    or not math.isclose(sum(p), 1.0, abs_tol=1e-5)
                    or LABELS[p.index(max(p))] != row["prediction"]):
                raise ValueError(f"Invalid probabilities for {row['sample_id']}")
        predictions[arm] = [r["prediction"] for r in rows]
    report = {arm: offline.summary(gold, p) for arm, p in predictions.items()}
    report["delta"] = baseline_summary.paired_delta(
        [data.group_metadata(r)["qid"] for r in dev], gold, predictions["gold"], predictions["distill"]
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data.write_json(args.output, score(args.directory))
