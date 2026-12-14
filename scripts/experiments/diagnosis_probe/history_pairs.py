"""Inventory same-question pairs and export masked training histories for evidence review."""

import argparse
import hashlib
import itertools
from collections import Counter, defaultdict
from pathlib import Path

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.diagnosis_probe import eval_official_labels as ev
from scripts.experiments.longtutor_reeval import run as archive
from scripts.experiments.opd_evolver.slow_cycle_data import OFFICIAL

ROOT = Path("outputs/pa_opsd")
TARGET = {"Recall Failure", "Procedural Error"}
TRAIN = ROOT / "opsd420_kl_review_20261209_r1/train_packet"
FINAL = ROOT / "official_opsd420_55053_20261209_r1/migration_to_bupt/eval_420_r2"
REPLAY = ROOT / "replay_rule_autodl_55053_20261210_r1/returned/generated"


def subject(row):
    return row["question_info"].split("\n时间:")[0].strip()


def load(split):
    if split == "train":
        folder, pred, sha = (
            TRAIN,
            REPLAY / "official_opsd420/official_420.jsonl",
            "ba1fd208efb8a39bd76b73d5a56ef1bac074f784add91409e25ef004405d29cf",
        )
        pinned = "f19ded5411fc6b4bda4a306abecdc41c78509d27e7c84038af43ef41c4925d00"
    else:
        folder, pred, sha = (
            OFFICIAL,
            FINAL / "official_140.jsonl",
            "12370dd28176387ed12433021f81c01e8c4c3e80cc91ec6eb686bfb1dcb4398c",
        )
        pinned = ev.BUNDLE
    if (
        archive.digest(folder / "manifest.json") != pinned
        or archive.digest(pred) != sha
    ):
        raise ValueError("Unexpected split or checkpoint predictions")
    manifest = archive.read_json(folder / "manifest.json")
    ids = manifest["ids"]
    for name in ("inputs.jsonl", "base.jsonl", "gold.jsonl"):
        if archive.digest(folder / name) != manifest["files"][name]:
            raise ValueError(name)
    gold, base, final = [
        archive.prediction_rows(path, ids)
        for path in (folder / "gold.jsonl", folder / "base.jsonl", pred)
    ]
    samples = {}
    for key, row in zip(ids, archive.rows(folder / "inputs.jsonl"), strict=True):
        if (
            key
            != str(row["uid"])
            + "||"
            + hashlib.sha256(row["question_info"].encode()).hexdigest()
            or len(row["history_info"]) != 199
        ):
            raise ValueError("Unmatched history")
        samples[key] = (
            row,
            gold[key]["diagnosis"],
            base[key]["diagnosis"],
            final[key]["diagnosis"],
        )
    return samples


def inventory(samples):
    groups = defaultdict(list)
    for key, (row, *_) in samples.items():
        groups[subject(row)].append(key)
    for question, keys in sorted(groups.items()):
        for a, b in itertools.combinations(sorted(keys), 2):
            x, y = samples[a], samples[b]
            if x[0]["uid"] == y[0]["uid"]:
                continue
            yield {
                "qid": fields(question)["qid"],
                "question": question,
                "a": a,
                "b": b,
                "gold": [x[1], y[1]],
                "base": [x[2], y[2]],
                "opsd": [x[3], y[3]],
            }


def public_case(row):
    now = fields(row["question_info"])["date"]
    prior = []
    for i, text in enumerate(row["history_info"], 1):
        stamp = fields(text)["date"]
        if not now or not stamp or stamp > now:
            raise ValueError("Missing time or future record")
        if stamp < now:
            prior.append({"position": i, "text": text})
    return {"current": row["question_info"], "prior": prior}


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    for split in ("train", "dev"):
        samples = load(split)
        pairs = list(inventory(samples))
        archive.write_rows(out / f"{split}_pairs.jsonl", pairs)
        focus = [p for p in pairs if set(p["gold"]) == TARGET]
        report[split] = {
            "samples": len(samples),
            "different_label_pairs": sum(p["gold"][0] != p["gold"][1] for p in pairs),
            "focus_pairs": len(focus),
            "focus_qids": len({p["qid"] for p in focus}),
            "focus_students": len(
                {samples[p[k]][0]["uid"] for p in focus for k in ("a", "b")}
            ),
            "pairs_per_qid": dict(Counter(p["qid"] for p in focus)),
            "both_correct": {
                arm: sum(p[arm] == p["gold"] for p in focus) for arm in ("base", "opsd")
            },
        }
        if split == "train":
            # Mix matching and different diagnoses; one question per pair; hide the condition.
            rank = lambda s: hashlib.sha256(
                ("history-pair-v1|" + s).encode()
            ).hexdigest()
            chosen = []
            used = set()
            for pool, limit in (
                (focus, 5),
                ([p for p in pairs if set(p["gold"]) < TARGET], 3),
            ):
                count = 0
                for p in sorted(pool, key=lambda p: rank(p["a"] + p["b"])):
                    if p["qid"] not in used and "-image" not in p["question"]:
                        chosen.append(p)
                        used.add(p["qid"])
                        count += 1
                    if count == limit:
                        break
            blind, mapping = [], []
            for i, p in enumerate(sorted(chosen, key=lambda p: rank(p["qid"])), 1):
                for j, key in enumerate(sorted((p["a"], p["b"]), key=rank), 1):
                    code = f"P{i:02}-{j}"
                    blind.append(dict(case=code, **public_case(samples[key][0])))
                    mapping.append({"case": code, "key": key, "gold": samples[key][1]})
            archive.write_rows(out / "blind.jsonl", blind)
            archive.write_rows(out / "mapping.jsonl", mapping)
        else:
            keys = {p[k] for p in focus for k in ("a", "b")}
            used = {p["qid"] for p in focus}
            controls = [p for p in pairs if set(p["gold"]) < TARGET]

            def digest(value):
                return hashlib.sha256(value.encode()).hexdigest()

            count = 0
            for p in sorted(controls, key=lambda p: digest(p["a"] + p["b"])):
                if p["qid"] not in used:
                    keys.update((p["a"], p["b"]))
                    used.add(p["qid"])
                    count += 1
                    if count == 2:
                        break
            keyed = [(f"D{i:02}", k) for i, k in enumerate(sorted(keys, key=digest), 1)]
            archive.write_rows(
                out / "dev_blind.jsonl",
                (dict(case=code, **public_case(samples[k][0])) for code, k in keyed),
            )
            archive.write_rows(
                out / "dev_mapping.jsonl",
                ({"case": code, "key": k, "gold": samples[k][1]} for code, k in keyed),
            )
    archive.write_json(out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
