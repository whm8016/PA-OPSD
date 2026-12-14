"""Bind blind citations to original rows and prepare auxiliary targets and diagnostic interventions."""

import argparse
from pathlib import Path

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.diagnosis_probe import history_pairs as pairs
from scripts.experiments.longtutor_reeval import run as archive


def build(folder, split, out, answer_hash, blind_hash):
    samples = pairs.load(split)
    prefix = "" if split == "train" else "dev_"
    path = folder / (prefix + "blind_answers.jsonl")
    if archive.digest(folder / (prefix + "blind.jsonl")) != blind_hash:
        raise ValueError("Changed blind panel")
    if archive.digest(path) != answer_hash:
        raise ValueError("Changed reviewer submission")
    answers, mapping, blind = [
        archive.index(archive.rows(p), "case")
        for p in (
            path,
            folder / (prefix + "mapping.jsonl"),
            folder / (prefix + "blind.jsonl"),
        )
    ]
    if answers.keys() != mapping.keys() or answers.keys() != blind.keys():
        raise ValueError("Incomplete review")
    review, examples = [], []
    for case, ref in mapping.items():
        row, gold, base, opsd = samples[ref["key"]]
        public = pairs.public_case(row)
        if blind[case] != dict(case=case, **public) or gold != ref["gold"]:
            raise ValueError("Review input changed")
        ans = answers[case]
        if (
            ans["label"] not in pairs.TARGET | {"insufficient"}
            or not ans["observation"]
            or not ans["limitation"]
        ):
            raise ValueError("Invalid review")
        source = {r["position"]: r["text"] for r in public["prior"]}
        pos = ans["position"]
        cited = source.get(pos)
        if pos is None:
            if ans["qid"] is not None or ans["label"] != "insufficient":
                raise ValueError("Unbound citation")
        elif (
            type(pos) is not int or not cited or fields(cited)["qid"] != str(ans["qid"])
        ):
            raise ValueError(
                "Citation not present at the specified strict-prior position"
            )
        review.append(
            dict(**ans, key=ref["key"], gold=gold, base=base, opsd=opsd, citation=cited)
        )
        if cited is None:
            continue
        if split == "train":
            examples.append(
                {
                    "key": ref["key"],
                    "case": case,
                    "task": "historical_evidence",
                    "question": row["question_info"],
                    "history": list(source.values()),
                    "original_positions": list(source),
                    "target": {
                        "position": pos,
                        "qid": str(ans["qid"]),
                        "observation": ans["observation"],
                        "limitation": ans["limitation"],
                    },
                }
            )
        else:
            # These are auxiliary diagnosis-only probes. Memory questions referring to
            # removed records would make official composite scoring uninterpretable.
            qtags = set(fields(row["question_info"])["concepts"])
            options = [
                i
                for i, t in source.items()
                if i != pos
                and fields(t)["qid"] != str(ans["qid"])
                and fields(t)["result"] == fields(cited)["result"]
                and abs(len(t) - len(cited)) <= max(4, len(cited) * 0.20)
                and not qtags.intersection(fields(t)["concepts"])
            ]
            # Prefer similar text length among unrelated records with the same outcome.
            control = (
                min(options, key=lambda i: (abs(len(source[i]) - len(cited)), i))
                if options
                else None
            )
            interventions = {"full": None, "drop_primary": pos, "only_primary": None}
            if control:
                interventions["drop_unrelated"] = control
            for arm, omit in interventions.items():
                kept = (
                    [pos] if arm == "only_primary" else [i for i in source if i != omit]
                )
                examples.append(
                    {
                        "key": ref["key"],
                        "case": case,
                        "arm": arm,
                        "question": row["question_info"],
                        "history": [source[i] for i in kept],
                        "original_positions": kept,
                        "removed_position": omit,
                        "citation_position": pos,
                        "control_position": control,
                    }
                )
    out.mkdir(parents=True, exist_ok=False)
    archive.write_rows(out / "review.jsonl", review)
    archive.write_rows(out / "examples.jsonl", examples)
    archive.write_json(
        out / "receipt.json",
        {
            "split": split,
            "review_sha256": answer_hash,
            "blind_sha256": blind_hash,
            "reviewed": len(review),
            "with_citation": sum(r["citation"] is not None for r in review),
            "inclined": sum(r["label"] != "insufficient" for r in review),
            "inclined_correct": sum(r["label"] == r["gold"] for r in review),
            "examples": len(examples),
            "examples_sha256": archive.digest(out / "examples.jsonl"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("split", choices=("train", "dev"))
    cli.add_argument("out", type=Path)
    cli.add_argument("--answer-sha256", required=True)
    cli.add_argument("--blind-sha256", required=True)
    args = cli.parse_args()
    build(args.folder, args.split, args.out, args.answer_sha256, args.blind_sha256)
