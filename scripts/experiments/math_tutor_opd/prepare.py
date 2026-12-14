"""Prepare small matched comparisons using only the published training and development folds."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections import defaultdict
from functools import cache
from itertools import pairwise
from pathlib import Path

UPSTREAM = "ab850043e62758ee92145b527f04d85f45f07b56"
PROMPT_SHA = "053405986e87f0e41bc55fe1eff3186f5049d13e9337c5b3b5599282db88017e"


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def group(row):
    # Published formatting prepends the exercise as the first tutor utterance.
    history = row["dialog_history"].strip()
    if not history.startswith("Tutor:"):
        raise ValueError("missing initial tutor turn")
    prefix = re.split(r"\n(?:Tutor|Teacher|Student):", history, maxsplit=1)[0]
    question = " ".join(prefix.removeprefix("Tutor:").casefold().split())
    if not question:
        raise ValueError("empty problem")
    return question


def question_key(row):
    return hashlib.sha256(group(row).encode()).hexdigest()


def pick(rows, count, forbidden, salt):
    ordered = sorted(
        rows,
        key=lambda r: hashlib.sha256(
            (salt + str(r["id"]) + r["dialog_history"]).encode()
        ).digest(),
    )
    result = []
    for row in ordered:
        key = question_key(row)
        if (
            key in forbidden
            or not row["gold_solution"].strip()
            or not valid_history(row["dialog_history"])
        ):
            continue
        forbidden.add(key)
        result.append(row)
        if len(result) == count:
            return result
    raise ValueError(
        f"only {len(result)} eligible distinct exercises for requested {count}"
    )


def valid_history(history):
    declared = re.findall(r"(?m)^([A-Za-z][A-Za-z -]{0,25}):", history)
    if not declared or set(declared) - {"Tutor", "Teacher", "Student"}:
        return False
    turns = re.split(r"(?m)^(Tutor|Teacher|Student):[ \t]*", history.strip())
    if turns[0] or turns[1] != "Tutor" or turns[-2] != "Student":
        return False
    seen = list(zip(turns[1::2], (t.strip() for t in turns[2::2]), strict=True))
    return all(t for _, t in seen) and all(a != b for a, b in pairwise(seen))


def prepare(
    root,
    out,
    n,
    benchmark_repo,
    warm_count=None,
    dev_pairs=None,
    per_stratum=1,
    balanced=False,
    feedback_update_source=None,
):
    warm_count = n if warm_count is None else warm_count
    dev_pairs = n if dev_pairs is None else dev_pairs
    if min(n, warm_count, dev_pairs) < 2 or per_stratum < 1:
        raise ValueError("at least two groups for the shuffled control")
    src = root / "train.py"
    if hashlib.sha256(src.read_bytes()).hexdigest() != PROMPT_SHA:
        raise ValueError("author prompt implementation revision mismatch")
    spec = importlib.util.spec_from_file_location("pinned_math_tutor_upstream", src)
    upstream = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = upstream
    spec.loader.exec_module(upstream)
    hashes = {}

    benchmark_rev = "6faed173ec2bef55cb899b2a3e0f93982f9cb176"
    reserved = set()
    benchmark_questions = set()
    for name in ("mathdial_bridge", "mathdial_bridge_hard"):
        fname = f"datasets/{name}.json"
        blob = subprocess.check_output(
            ["git", "-C", str(benchmark_repo), "show", benchmark_rev + ":" + fname]
        )
        hashes[fname] = hashlib.sha256(blob).hexdigest()
        benchmark_questions.update(x["problem"] for x in json.loads(blob))
        reserved.update(
            hashlib.sha256(
                " ".join(x["problem"].casefold().split()).encode()
            ).hexdigest()
            for x in json.loads(blob)
        )

    def load(kind, fold):
        name = f"data/training_sets/{kind}/{kind}_{fold}.json.gz"
        path = root / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)

    train_pairs, published_dev_pairs = load("dpo", "train"), load("dpo", "dev")
    feedback_dev = load("dialog_data_ft", "dev")
    # Restrict to the single-learner-attempt format for exact exercise extraction.
    # These sources are explicitly constructed with separate question and attempt fields upstream.
    sources = {"mr_gsm8k_l0", "prm800k_l0"}
    dev = [r for r in published_dev_pairs if r["dataset"] in sources]
    train = [r for r in train_pairs if r["dataset"] in sources]
    from scripts.experiments.tutoring_screen.run import load as load_project

    project = {}
    for fold in ("train", "dev"):
        manifest = Path("outputs/mathdial_opd/prep_20261211_r2") / (fold + ".jsonl")
        project[("mathdial", fold)] = {
            hashlib.sha256(
                " ".join(json.loads(line)["question"].casefold().split()).encode()
            ).hexdigest()
            for line in manifest.read_text(encoding="utf-8").splitlines()
        }
    socra_train, socra_dev, _, _ = load_project("socrateach")
    project[("socra_teach_multi", "train")] = {r[1] for r in socra_train}
    project[("socra_teach_multi", "dev")] = {r[1] for r in socra_dev}

    def select_pairs(rows, count, used, salt):
        if not balanced:
            return pick(rows, count, used, salt)
        halves = []
        for source, k in (
            ("mr_gsm8k_l0", count // 2),
            ("prm800k_l0", count - count // 2),
        ):
            eligible_pairs = [
                r
                for r in rows
                if r["dataset"] == source
                and r["preferred"].strip()
                and r["non_preferred"].strip()
                and r["preferred"].strip() != r["non_preferred"].strip()
            ]
            halves.append(pick(eligible_pairs, k, used, salt))
        return sorted(
            halves[0] + halves[1],
            key=lambda r: hashlib.sha256((salt + question_key(r)).encode()).digest(),
        )

    def eligible(rows, source, fold, correct=None):
        return [
            r
            for r in rows
            if r["dataset"] == source
            and (source != "socra_teach_multi" or "_train_" in str(r["id"]))
            and question_key(r) in project[(source, fold)]
            and (correct is None or r["is_correct"] is correct)
        ]

    open_groups = set()
    open_dev = []
    for source in ("mathdial", "socra_teach_multi"):
        for correct in (False, True):
            open_dev += pick(
                eligible(feedback_dev, source, "dev", correct),
                per_stratum,
                open_groups,
                "open",
            )
    evaluation = select_pairs(dev, dev_pairs, open_groups, "dev")

    def shingles(text):
        words = re.findall(r"[a-z]+|[0-9]+", text.casefold())
        words = ["num" if w.isdigit() else w for w in words]
        return set(zip(words, words[1:], words[2:]))

    indexed = defaultdict(set)
    features = []
    for text in sorted(benchmark_questions | {group(r) for r in evaluation + open_dev}):
        terms = shingles(text)
        for t in terms:
            indexed[t].add(len(features))
        features.append(terms)

    @cache
    def near_eval(text):
        if not balanced:
            return False
        terms = shingles(text)
        hits = defaultdict(int)
        for t in terms:
            for idx in indexed.get(t, ()):
                hits[idx] += 1
        return any(
            2 * common >= 0.90 * (len(terms) + len(features[idx]) - common)
            for idx, common in hits.items()
        )

    used = {question_key(r) for r in dev} | open_groups
    used.update(reserved)
    used.update(
        question_key(r)
        for r in feedback_dev
        if r["dataset"] in sources | {"mathdial", "socra_teach_multi"}
    )
    for source in ("mathdial", "socra_teach_multi"):
        used.update(project[(source, "dev")])
    feedback_train = load("dialog_data_ft", "train")
    if balanced:
        feedback_train = [
            r
            for r in feedback_train
            if r["dataset"] in {"mathdial", "socra_teach_multi"}
            and not near_eval(group(r))
        ]
        train = [r for r in train if not near_eval(group(r))]
    warm = []
    for source, count in (
        ("mathdial", warm_count // 2),
        ("socra_teach_multi", warm_count - warm_count // 2),
    ):
        warm += pick(eligible(feedback_train, source, "train"), count, used, "warm")
    if balanced:
        warm.sort(
            key=lambda r: hashlib.sha256(
                ("warmorder" + question_key(r)).encode()
            ).digest()
        )
    if feedback_update_source:
        if not balanced or feedback_update_source not in {
            "mathdial",
            "socra_teach_multi",
        }:
            raise ValueError(
                "feedback updates require a balanced, named tutoring source"
            )
        train = [
            r
            for r in eligible(feedback_train, feedback_update_source, "train")
            if r["tutor_response"].strip()
        ]
        update = []
        for correct, count in ((False, n // 2), (True, n - n // 2)):
            update.extend(
                pick(
                    [r for r in train if r["is_correct"] is correct],
                    count,
                    used,
                    "feedback_update",
                )
            )
        update.sort(
            key=lambda r: hashlib.sha256(
                ("order-feedback" + question_key(r)).encode()
            ).digest()
        )
    else:
        update = select_pairs(train, n, used, "update")
    if any(question_key(r) in reserved for r in warm + update):
        raise RuntimeError("training problem appears in public benchmark")
    # Reserve a distinct same-source training exercise for each negative-control solution.
    donors = {}
    for r in update:
        pool = [
            v
            for v in train
            if v["dataset"] == r["dataset"]
            and v["is_correct"] == r["is_correct"]
            and v["gold_solution"].strip() != r["gold_solution"].strip()
        ]
        donors[question_key(r)] = pick(pool, 1, used, "donor" + question_key(r))[0]

    def prompt(r, source, variant):
        sample = dict(
            r,
            tutor_response=r.get("preferred", r.get("tutor_response")),
            gold_solution=source["gold_solution"],
        )
        return upstream.build_feedback_sample(
            sample, source["is_correct"], input_var=variant
        )["prompt"]

    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (
        ("warm", warm),
        ("update", update),
        ("dev", evaluation),
        ("open_dev", open_dev),
    ):
        packed = []
        for i, r in enumerate(rows):
            donor = (
                donors[question_key(r)]
                if name == "update"
                else rows[(i + 1) % len(rows)]
            )
            correct = r["is_correct"]
            if type(correct) is not bool:
                raise ValueError("invalid correctness flag")

            packed.append(
                {
                    "id": r["id"],
                    "group": question_key(r),
                    "dataset": r["dataset"],
                    "is_correct": correct,
                    "aspect": r.get("aspect"),
                    "weight": upstream.ASPECT_WEIGHTS.get(r.get("aspect"), 1.0),
                    "public": prompt(r, r, "v1"),
                    "privileged": prompt(r, r, "v4"),
                    "swapped": prompt(r, donor, "v4"),
                    "donor_group": question_key(donor),
                    "chosen": r.get("preferred", r.get("tutor_response")),
                    "rejected": r.get("non_preferred"),
                    "dpo_public": upstream.build_dpo_prompt(r, input_var="v1"),
                }
            )
        save(out / (name + ".json"), packed)
    save(
        out / "manifest.json",
        {
            "upstream": UPSTREAM,
            "benchmark_commit": benchmark_rev,
            "excluded_benchmark_questions": len(reserved),
            "training_benchmark_overlap": 0,
            "source_sha256": hashes,
            "fold_counts": {
                "warm": len(warm),
                "update": len(update),
                "dev": len(evaluation),
                "open_dev": len(open_dev),
            },
            "balanced_pairs": balanced,
            "near_duplicate_filter": "training and donors vs selected development and all benchmark; number-normalized word trigram Jaccard >= 0.45"
            if balanced
            else None,
            "update_sources": [feedback_update_source]
            if feedback_update_source
            else sorted(sources),
            "update_supervision": "next tutor reply"
            if feedback_update_source
            else "published preference pairs",
            "warm_and_open_sources": ["mathdial", "socra_teach_multi"],
            "open_dev_counts": per_stratum,
            "exclusion": "published development exercises in selected sources",
            "metric": "within-pair reply likelihood, development only",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--benchmark-repo", type=Path, required=True)
    p.add_argument("--warm-count", type=int)
    p.add_argument("--dev-pairs", type=int)
    p.add_argument("--open-per-stratum", type=int, default=1)
    p.add_argument("--balanced", action="store_true")
    p.add_argument(
        "--feedback-update-source", choices=("mathdial", "socra_teach_multi")
    )
    args = p.parse_args()
    prepare(
        args.upstream,
        args.out,
        args.count,
        args.benchmark_repo,
        args.warm_count,
        args.dev_pairs,
        args.open_per_stratum,
        args.balanced,
        args.feedback_update_source,
    )
