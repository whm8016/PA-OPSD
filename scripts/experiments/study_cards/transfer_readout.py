"""Post-hoc evidence and linear decision margins for the 14 frozen transfer cases."""

import argparse
from pathlib import Path

import joblib
import numpy as np

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.diagnosis_probe import offline, question_history
from scripts.experiments.gold_evidence_first import data
from scripts.experiments.study_cards import classifier_content as cc
from scripts.experiments.study_cards.time_boundary import OLD

# The cited IDs were transcribed from dev reference reasons, for readout only.
CITATIONS = {
    "13080": ["2413", "2418"],
    "8691": ["1268"],
    "14619": ["242"],
    "8422": ["1936"],
    "4136": ["1836"],
    "6083": ["242"],
    "1892": ["1321", "1324"],
    "14207": ["734", "736"],
    "7133": ["3588"],
    "13253": ["4138"],
    "11210": ["781"],
    "3765": ["1361", "159"],
    "2192": ["4138"],
    "13666": ["231"],
}


def run(out):
    model = joblib.load(OLD / "classifier.joblib")
    snapshots = joblib.load(OLD / "irt.joblib")
    cases = {r["id"]: r for r in data.read_jsonl(out / "migration.jsonl")}
    output = []
    for r in data.read_jsonl(offline.SOURCE / data.DEV_PROMPTS):
        key = r["sample_id"]
        if key not in cases:
            continue
        case = cases[key]
        cur, hist = cc.unpack(r)
        uid = key.split("||")[0]
        stats, _, _ = cc.features(cur, hist, snapshots[cc.month(cur)])
        stem = question_history.stem(r)
        x = np.array(
            [[stem, *[np.nan if v is None else v for v in stats]]], dtype=object
        )
        prediction = model.predict(x)[0]
        assert prediction == case["previous"]
        linear = model[-1]
        scores = linear.decision_function(model[0].transform(x))[0]
        transfer = list(linear.classes_).index("Transfer Deficit")
        rival = max((i for i in range(4) if i != transfer), key=lambda i: scores[i])
        diff = linear.coef_[transfer] - linear.coef_[rival]
        transformed = model[0].transform(x)
        terms = np.asarray(transformed.multiply(diff).toarray()).ravel()
        contrib = {
            k: float(terms[s].sum())
            for k, s in model[0].output_indices_.items()
            if k != "remainder"
        }
        contrib["intercept"] = float(
            linear.intercept_[transfer] - linear.intercept_[rival]
        )
        margin = float(scores[transfer] - scores[rival])
        assert np.isclose(sum(contrib.values()), margin)
        cites = []
        for pos, h in enumerate(hist, 1):
            p = fields(h)
            if p["qid"] in CITATIONS[uid]:
                cites.append(
                    {
                        "qid": p["qid"],
                        "pos": pos,
                        "days": (fields(cur)["date"] - p["date"]).total_seconds()
                        / 86400,
                        "outcome": p["result"],
                        "text": h.split("\n知识点:")[0],
                    }
                )
        output.append(
            dict(
                case,
                citations=cites,
                cited_ids=CITATIONS[uid],
                rival=linear.classes_[rival],
                transfer_margin=margin,
                contributions=contrib,
            )
        )
    assert {r["id"].split("||")[0] for r in output} == set(CITATIONS)
    data.write_rows(out / "transfer_evidence.jsonl", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
