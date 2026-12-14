"""Aggregate per-exercise predictions from repeated, matched tutoring runs."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .benchmark import read, write

COMP = (
    ("privileged", "sft"),
    ("privileged", "dpo"),
    ("privileged", "online"),
    ("privileged", "swapped"),
    ("online", "cached"),
    ("gated", "sft"),
    ("gated", "dpo"),
    ("gated", "online"),
    ("gated", "privileged"),
    ("gated", "random_gate"),
    ("sft", "anchor"),
    ("dpo", "anchor"),
)


def load_seed(spec, expected):
    scores = {}
    for split in ("author", "benchmark"):
        for dirname in spec[split]:
            path = Path(dirname)
            status = read(path / "status.json")
            if status["state"] != "complete":
                raise ValueError("incomplete scorer")
            for arm in read(path / "summary.json"):
                source = status["sources"][arm]
                if (
                    arm not in ("base", "tutorrl")
                    and source["training_seed"] != spec["seed"]
                ):
                    raise ValueError("trained arm from incorrect seed")
                if (
                    hashlib.sha256(
                        Path(source["generation_path"]).read_bytes()
                    ).hexdigest()
                    != source["response_sha256"]
                ):
                    raise ValueError("recorded generation file has changed")
                rows = read(path / (arm + ".json"))
                keys = [(r.get("task", "author"), r["group"]) for r in rows]
                if len(keys) != len(set(keys)) or set(keys) != expected[split]:
                    raise ValueError("evaluation arm uses a different exercise set")
                for r in rows:
                    task = r.get("task", "author")
                    key = (task, arm, r["group"])
                    if key in scores and scores[key] != r:
                        raise ValueError("conflicting duplicate readouts")
                    scores[key] = r
    return scores


def comparisons(seeds):
    first = seeds[0]
    if any(set(s) != set(first) for s in seeds):
        raise ValueError("seeds used different arms or questions")
    tasks = sorted({task for task, _, _ in first})
    all_arms = {a for _, a, _ in first}
    for t in tasks:
        cohorts = {
            a: {q for tt, aa, q in first if tt == t and aa == a} for a in all_arms
        }
        if any(ids != cohorts["sft"] for ids in cohorts.values()):
            raise ValueError("unmatched per-arm exercise set")
    out = {}
    for task in [*tasks, "benchmark_combined"]:
        selected = (
            [t for t in tasks if t != "author"]
            if task == "benchmark_combined"
            else [task]
        )
        for pop in (
            ["all", "mathdial", "socra_teach_multi", "author_true", "author_false"]
            if task == "author"
            else ["all"]
        ):
            cohorts = []
            for t in selected:
                rows = [
                    (q, r) for (tt, a, q), r in first.items() if tt == t and a == "sft"
                ]
                cohorts.append(
                    sorted(
                        (t, q)
                        for q, r in rows
                        if pop == "all"
                        or r.get("dataset") == pop
                        or (
                            pop.startswith("author_")
                            and r.get("is_correct") is (pop == "author_true")
                        )
                    )
                )
            if not all(cohorts):
                raise ValueError("empty subgroup")
            keys = [k for part in cohorts for k in part]
            if len({q for _, q in keys}) != len(keys):
                raise ValueError("nonindependent exercise across confirm tasks")
            outkey = task + "/" + pop
            out[outkey] = {}
            arms = sorted({a for t, a, _ in first if t in selected})
            arm_data = {}
            for a in arms:
                records = [[s[t, a, q] for t, q in keys] for s in seeds]
                win = np.array([[r["win"] for r in run] for run in records])
                reward = np.array(
                    [[r["generated_score"] for r in run] for run in records]
                )
                refs = np.array(
                    [[r["reference_score"] for r in run] for run in records]
                )
                if not (refs == refs[0]).all():
                    raise ValueError("reference scoring mismatch across seeds")
                arm_data[a] = (win, reward, refs)
            anchor_refs = arm_data["sft"][2]
            if any(not (v[2] == anchor_refs).all() for v in arm_data.values()):
                raise ValueError("reference scoring mismatch across arms")
            rng = np.random.default_rng(20261212)
            offsets = np.cumsum([0, *[len(c) for c in cohorts]])
            samples = np.concatenate(
                [
                    rng.integers(offsets[i], offsets[i + 1], size=(10000, len(c)))
                    for i, c in enumerate(cohorts)
                ],
                axis=1,
            )
            out[outkey]["n_exercises"] = len(keys)
            out[outkey]["per_arm_wins"] = {
                a: v[0].sum(axis=1).tolist() for a, v in arm_data.items()
            }
            results = {}
            for a, b in COMP:
                aw, ar, _ = arm_data[a]
                bw, br, _ = arm_data[b]
                diff = (aw - bw).mean(axis=0)
                interval = np.quantile(diff[samples].mean(axis=1), [0.025, 0.975])
                results[a + "-" + b] = {
                    "delta_pp": float(100 * diff.mean()),
                    "paired_exercise_bootstrap_95_pp": (100 * interval).tolist(),
                    "delta_per_seed_pp": (100 * (aw - bw).mean(axis=1)).tolist(),
                    "head_to_head_wtl_by_seed": [
                        [int((x > y).sum()), int((x == y).sum()), int((x < y).sum())]
                        for x, y in zip(ar, br, strict=True)
                    ],
                }
            out[outkey]["comparisons"] = results
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    idx = read(a.index)
    if sorted(s["seed"] for s in idx["seeds"]) != [20261212, 20261213]:
        raise ValueError("expected two distinct prespecified training seeds")
    expected = {}
    for split, case in idx["cases"].items():
        file = Path(case["path"])
        if hashlib.sha256(file.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError("case manifest digest mismatch")
        expected[split] = {(r.get("task", "author"), r["group"]) for r in read(file)}
    res = comparisons([load_seed(s, expected) for s in idx["seeds"]])
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "paired.json", res)
    write(a.out / "analysis_input.json", idx)
