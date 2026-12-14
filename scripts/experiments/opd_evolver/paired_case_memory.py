"""Read counterexamples from training questions where both diagnoses occurred."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from scripts.experiments.opd_evolver import conditional_memory as cm
from scripts.experiments.opd_evolver import recall_exception as ex


def describe(row):
    facts = cm.evidence(row)
    vector = []
    for scope in cm.SCOPES:
        group = facts[scope]
        vector.extend(
            [
                math.log1p(group["n"]) / math.log(200),
                (1 + group["right"]) / (2 + group["n"]),
            ]
        )
        for key in ("last_right", "last_wrong"):
            hit = group[key]
            vector.append(
                math.log1p(min(hit["days"], 365)) / math.log(366) if hit else 1.0
            )
            vector.append(float(hit is not None))
    return {
        "vector": vector,
        "facts": facts,
        "gate": ex.fires(facts, ex.GATE),
        "qid": cm.fields(row["question_info"])["qid"],
    }


def bank(cases):
    by_q = defaultdict(lambda: defaultdict(list))
    for r in cases:
        if r["gate"] and r["gold"] in (cm.RECALL, ex.PROCEDURE):
            by_q[r["qid"]][r["gold"]].append(r)
    return {q: g for q, g in by_q.items() if cm.RECALL in g and ex.PROCEDURE in g}


def lookup(r, memory):
    matches = []
    if r["gate"]:
        for q, pair in memory.items():
            if q == r["qid"]:
                continue

            def nearest(examples):
                return min(
                    (
                        sum(
                            abs(a - b)
                            for a, b in zip(r["vector"], x["vector"], strict=True)
                        ),
                        x["id"],
                    )
                    for x in examples
                )

            pos = nearest(pair[ex.PROCEDURE])
            neg = nearest(pair[cm.RECALL])
            # Both sides must be nearby; each source question gets one vote.
            matches.append((max(pos[0], neg[0]), q, pos, neg))
    witnesses = [
        {
            "qid": q,
            "step_id": p[1],
            "recall_id": n[1],
            "step_distance": p[0],
            "recall_distance": n[0],
        }
        for _, q, p, n in sorted(matches)[:5]
    ]
    votes = sum(w["step_distance"] < w["recall_distance"] for w in witnesses)
    return {
        "changed": len(witnesses) == 5 and votes >= 4,
        "votes": votes,
        "witnesses": witnesses,
    }


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    _, src = cm.packet(
        cm.TRAIN, "f19ded5411fc6b4bda4a306abecdc41c78509d27e7c84038af43ef41c4925d00"
    )
    prior = cm.ar.index(
        cm.ar.rows(
            cm.checked(
                ex.OLD,
                "0ce39933f4f1aa4ba0f3a2dc1497f179002bcab44ad3afe3ca724b76ac68483c",
            )
        ),
        "id",
    )
    cases = [
        dict(describe(row), id=k, gold=prior[k]["gold"], fold=prior[k]["fold"])
        for k, row in src.items()
    ]
    oof = []
    for fold in range(5):
        mem = bank([r for r in cases if r["fold"] != fold])
        for r in cases:
            if r["fold"] == fold:
                oof.append(dict(r, **lookup(r, mem)))
    cm.ar.write_rows(out / "train_oof.jsonl", oof)
    mem = bank(cases)
    cm.ar.write_json(
        out / "frozen.json",
        {
            "questions": sorted(mem),
            "k": 5,
            "votes_min": 4,
            "scopes": cm.SCOPES,
            "train_oof": ex.score(oof),
        },
    )
    # Inputs and label join have been bound and audited by the exception experiment.
    stage = list(
        cm.ar.rows(
            cm.checked(
                ex.STAGE,
                "a25f48e61e7eccdf0f8222943b8bd4c3703fd71442a31bfcfefcc88793415c10",
            )
        )
    )
    decisions = []
    for item in stage:
        _, row = ex.stage_public(item)
        r = describe(row)
        if r["qid"] in {x["qid"] for x in cases} or item["sample_id"].split("||")[
            0
        ] in {k.split("||")[0] for k in src}:
            raise ValueError("Overlapping group")
        decisions.append(dict(r, id=item["sample_id"], **lookup(r, mem)))
    cm.ar.write_rows(out / "before_labels.jsonl", decisions)
    labels = {
        x["sample_id"]: json.loads(x["messages"][2]["content"])["diagnosis"]
        for x in stage
    }
    scored = [
        dict(r, gold=labels[r["id"]]) for r in cm.ar.rows(out / "before_labels.jsonl")
    ]
    cm.ar.write_rows(out / "stage_scored.jsonl", scored)
    cm.ar.write_json(
        out / "summary.json", {"oof": ex.score(oof), "stage": ex.score(scored)}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
