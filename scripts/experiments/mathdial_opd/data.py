"""Prepare short-context tutoring trajectories exclusively from the MathDial train split."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts.pa_opsd_contract import read_jsonl

MOVES = ("focus", "probing", "telling", "generic")
SEED = 20261211


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def write_rows(path, rows):
    with path.open("x", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def examples(dialogues):
    rows, rejected = [], []
    for index, record in enumerate(dialogues):
        history = []
        for turn, raw in enumerate(record["conversation"].split("|EOM|")):
            speaker, sep, utterance = raw.strip().partition(":")
            if not sep or not re.fullmatch(r"[A-Za-z]+", speaker):
                rejected.append(
                    [index, turn, "malformed speaker; remaining suffix excluded"]
                )
                break
            body = utterance.strip()
            if speaker.lower() == "teacher":
                match = re.match(r"^\(([^)]+)\)\s*(.*)$", body, re.DOTALL)
                action = match[1].strip().lower() if match else None
                body = match[2].strip() if match else body
                if (
                    history
                    and history[-1].startswith("Student: ")
                    and action in MOVES
                    and body
                ):
                    rows.append(
                        {
                            "id": f"{index}.{turn}",
                            "qid": str(record["qid"]),
                            "question": record["question"],
                            "mistake": record["student_incorrect_solution"],
                            "history": "\n".join(history),
                            "move": action,
                            "reply": body,
                            "solution": record["ground_truth"],
                            "confusion": record["teacher_described_confusion"],
                        }
                    )
                elif history:
                    rejected.append(
                        [index, turn, "missing action, reply or preceding student turn"]
                    )
                history.append("Tutor: " + body)
            else:
                history.append("Student: " + body)
    return rows, rejected


def diverse(rows, n, rng):
    pools = defaultdict(list)
    for r in rows:
        pools[r["qid"]].append(r)
    for pool in pools.values():
        rng.shuffle(pool)
    chosen = []
    while len(chosen) < n:
        keys = [k for k, v in pools.items() if v]
        if not keys:
            raise ValueError("insufficient eligible turns")
        rng.shuffle(keys)
        for k in keys[: n - len(chosen)]:
            chosen.append(pools[k].pop())
    return chosen


def prepare(source, out):
    rng = random.Random(SEED)
    rows, rejected = examples(read_jsonl(source))
    qids = sorted({r["qid"] for r in rows})
    rng.shuffle(qids)
    # Splits use question IDs, never individual turns. Reserve independent probe questions.
    dev_q, probe_q = set(qids[:150]), set(qids[150:310])
    dev = [r for r in rows if r["qid"] in dev_q]
    # The public dev protocol includes records whose private annotation is unavailable.
    annotated = [r for r in rows if (r["confusion"] or "").strip()]
    pool = [r for r in annotated if r["qid"] in probe_q]
    strata = [
        diverse([r for r in pool if r["move"] == move], 32, rng) for move in MOVES
    ]
    probe = [row for group in zip(*strata) for row in group]
    for r in probe:
        donor = rng.choice(
            [
                x
                for x in pool
                if x["qid"] != r["qid"] and x["confusion"] != r["confusion"]
            ]
        )
        r.update(
            donor_id=donor["id"],
            donor_qid=donor["qid"],
            wrong_confusion=donor["confusion"],
        )
    train = diverse(
        [r for r in annotated if r["qid"] not in dev_q | probe_q], 1024, rng
    )
    assert not (
        {r["question"].strip() for r in train}
        & {r["question"].strip() for r in dev + probe}
    )
    out.mkdir(parents=True, exist_ok=False)
    sets = {"train": train, "dev": dev, "probe": probe, "blind": diverse(dev, 100, rng)}
    for name, records in sets.items():
        write_rows(out / (name + ".jsonl"), records)
    save(
        out / "excluded.json",
        {
            "parse": rejected,
            "private_annotation_missing": [
                r["id"] for r in rows if not (r["confusion"] or "").strip()
            ],
        },
    )
    save(
        out / "manifest.json",
        {
            "seed": SEED,
            "source": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "eligible": len(rows),
            "files": {
                k: {
                    "turns": len(v),
                    "questions": len({r["qid"] for r in v}),
                    "moves": dict(Counter(r["move"] for r in v)),
                    "sha256": hashlib.sha256(
                        (out / (k + ".jsonl")).read_bytes()
                    ).hexdigest(),
                }
                for k, v in sets.items()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    prepare(Path("data/mathdial/hf/train.jsonl"), parser.parse_args().out)
