"""Fit corrections to out-of-fold diagnosis probabilities using strictly earlier history."""

import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeRegressor

from scripts.build_pa_opsd_gold_split import components
from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.diagnosis_probe import (
    baseline_summary,
    offline,
    question_history,
)
from scripts.experiments.gold_evidence_first import data

ROOT = Path("outputs/pa_opsd")
CARDS = ROOT / "study_cards/trajectory_20261208_r3"
FOLDS = ROOT / "history_question_baselines/tree/fold_predictions.jsonl"
PANEL = ROOT / "opdevolver_dev86_20261208_r2/paired_cases.jsonl"
LABELS = np.array(offline.run.LABELS)
ROUNDS = (0, 8, 24, 64, 128, 256)
DEPTHS = (2, 3)
RATE = 0.35


def prior_features(row):
    user = row["messages"][1]["content"]
    hist, tail = user.split("\n\n### CURRENT QUESTION\n")
    now = fields(tail.split("\n\n### MEMORY QUERIES\n")[0])
    blocks = re.split(r"(?m)(?=^\[\d+\]\r?$)", hist)[1:]
    if len(blocks) != 199:
        raise ValueError("Incomplete history")
    prior = []
    for block in blocks:
        h = fields(block)
        days = (now["date"] - h["date"]).total_seconds() / 86400
        if days < 0:
            raise ValueError("Future history")
        if days > 0 and h["result"] in ("正确", "错误"):
            prior.append((h, days))
    tags = now["concepts"]
    features = {}
    for name, matches in {
        "same_leaf": lambda h: bool(
            tags and h["concepts"] and tags[-1] == h["concepts"][-1]
        ),
        "same_tags": lambda h: bool(tags and set(h["concepts"]) == set(tags)),
        "same_question": lambda h: h["qid"] == now["qid"],
    }.items():
        hits = [(h["result"], d) for h, d in prior if matches(h)]
        for value, kind in (("正确", "right"), ("错误", "wrong")):
            gaps = [d for v, d in hits if v == value]
            features[f"{name}_{kind}_count"] = len(gaps)
            features[f"{name}_{kind}_days"] = np.log1p(min(gaps)) if gaps else -1
            features[f"{name}_{kind}_within4"] = sum(d <= 4 for d in gaps)
    return features


def baseline_logits(texts, base, y, fit, held):
    result = question_history.predict(
        texts, base, y, fit, held, joint_probabilities=True
    )
    return np.log([[p[label] for label in LABELS] for p in result["probabilities"]])


def correction_path(x, y, initial, held_x, held_initial, depth, rounds):
    score = initial.copy()
    held_score = held_initial.copy()
    targets = (y[:, None] == LABELS).astype(float)
    weights = len(y) / (len(LABELS) * targets.sum(0))
    trajectory = {0: held_score.copy()}
    trees = []
    for step in range(1, rounds + 1):
        tree = DecisionTreeRegressor(
            max_depth=depth, min_samples_leaf=10, random_state=42
        )
        tree.fit(x, targets - softmax(score, axis=1), sample_weight=targets @ weights)
        score += RATE * tree.predict(x)
        held_score += RATE * tree.predict(held_x)
        trees.append(tree)
        if step in ROUNDS:
            trajectory[step] = held_score.copy()
    return trajectory, trees


def fit_all_training(text, base, matrices, rows, meta, fit_labels, selection, out):
    _name, depth, rounds = selection
    groups = np.empty(560, dtype=int)
    for gid, group in enumerate(
        components([dict(m, index=i) for i, m in enumerate(meta[:560])])
    ):
        for item in group:
            groups[item["index"]] = gid
    logp = np.empty((560, 4))
    fold_number = np.empty(560, dtype=int)
    for f, (fit, held) in enumerate(
        StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
            groups, fit_labels, groups
        )
    ):
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("Shared group in pooled training")
        logp[held] = baseline_logits(text, base, fit_labels, fit, held)
        fold_number[held] = f
    data.write_rows(
        out / "fulltrain_oof.jsonl",
        [
            {
                "sample_id": r["sample_id"],
                "fold": int(fold_number[i]),
                "gold": fit_labels[i],
                "base_logp": logp[i].tolist(),
            }
            for i, r in enumerate(rows[:560])
        ],
    )
    external = baseline_logits(
        text, base, fit_labels, np.arange(560), np.arange(560, 700)
    )
    outputs = {"base_560": external}
    for arm, matrix in matrices.items():
        path, trees = correction_path(
            matrix[:560], fit_labels, logp, matrix[560:], external, depth, rounds
        )
        outputs[arm + "_560"] = path[rounds]
        joblib.dump(trees, out / (arm + "_560_trees.joblib"))
    return outputs


def choose_qwen(scores, answers):
    """Rank only labels proposed by the frozen generator, breaking ties in input order."""
    candidates = [label for label in answers if label in LABELS]
    return max(
        candidates, key=lambda label: scores[LABELS.tolist().index(label)], default=None
    )


def run(out, log_card=False):
    out.mkdir(parents=True, exist_ok=False)
    source = offline.SOURCE
    manifest = data.verify(source)
    train, stage, dev = [
        data.read_jsonl(source / f)
        for f in ("sft_memory_first.jsonl", "stage2.jsonl", data.DEV_PROMPTS)
    ]
    rows = train + stage + dev
    ids = [r["sample_id"] for r in rows]
    assert len(set(ids)) == 700 and [len(train), len(stage), len(dev)] == [
        420,
        140,
        140,
    ]
    assert not any(data.overlaps(train, stage + dev).values())
    cards = {r["sample_id"]: r for r in data.read_jsonl(CARDS / "cards.jsonl")}
    archive = {r["sample_id"]: r for r in data.read_jsonl(FOLDS)}
    y = np.array([data.assistant_target(r)["diagnosis"] for r in train])
    fold = np.array([archive[k]["fold"] for k in ids[:420]])
    assert len(archive) == 420 and all(
        archive[k]["gold"] == g for k, g in zip(ids[:420], y)
    )
    meta = [data.group_metadata(r) for r in rows]
    for group in components(
        [dict(m, fold=int(f)) for m, f in zip(meta[:420], fold, strict=True)]
    ):
        assert len({m["fold"] for m in group}) == 1
    text = np.array([question_history.stem(r) for r in rows])
    base = np.array([list(cards[k]["base"].values()) for k in ids], dtype=float)
    extra = np.array([list(cards[k]["extra"].values()) for k in ids], dtype=float)
    records = [prior_features(r) for r in rows]
    stats = np.column_stack((base, extra))
    matrices = {
        "history": np.nan_to_num(stats, nan=-1.0),
        "history_and_rule": np.nan_to_num(
            np.column_stack((stats, [list(r.values()) for r in records])), nan=-1.0
        ),
    }
    legacy_base = base
    if log_card:
        # Bound long-tailed counts and gaps before the linear model sees them.
        # The success fraction is already bounded and the two card gaps already logged.
        base = np.column_stack(
            [
                base[:, i] if key == "其中正确率" else np.log1p(base[:, i])
                for i, key in enumerate(cards[ids[0]]["base"])
            ]
            + [extra]
        )
    folds = sorted(set(fold.tolist()))
    fit_indices = np.arange(len(y))
    config = {
        "sklearn": sklearn.__version__,
        "initial": "log_card" if log_card else "raw",
        "seed": 42,
        "rounds": ROUNDS,
        "depths": DEPTHS,
        "rate": RATE,
        "minimum_leaf": 10,
        "train_ids": ids[:420],
        "stage_ids": ids[420:560],
        "dev_ids": ids[560:],
        "inputs": {
            str(p): data.digest(p)
            for p in [CARDS / "cards.jsonl", FOLDS, PANEL, Path(__file__)]
        },
        "source": manifest["files"],
        "rule_features": list(records[0]),
        "folds": fold.tolist(),
        "baseline_features": list(cards[ids[0]]["base"]),
        "card_features": list(cards[ids[0]]["extra"]),
        "selection": "maximum pooled grouped OOF Macro-F1, then fewer rounds, smaller depth, history only",
        "panel_fusion": "for classifier top probability below 0.50 use archived Qwen label if valid",
    }
    data.write_json(out / "config.json", config)
    fold_logits = np.empty((420, 4))
    inner_logits = {}
    # The same pair of held folds is needed twice, with training on the other three.
    for i in folds:
        hold = fit_indices[fold == i]
        fold_logits[hold] = baseline_logits(text, base, y, fit_indices[fold != i], hold)
        for j in folds:
            if j <= i:
                continue
            mask = np.isin(fold, [i, j])
            held = fit_indices[mask]
            logp = baseline_logits(text, base, y, fit_indices[~mask], held)
            inner_logits[i, j] = logp[fold[held] == j]
            inner_logits[j, i] = logp[fold[held] == i]
    configs = {}
    for i in folds:
        fit, hold = fit_indices[fold != i], fit_indices[fold == i]
        inner = np.empty((420, 4))
        for j in folds:
            if j != i:
                inner[fold == j] = inner_logits[i, j]
        for name, matrix in matrices.items():
            for depth in DEPTHS:
                path, _ = correction_path(
                    matrix[fit],
                    y[fit],
                    inner[fit],
                    matrix[hold],
                    fold_logits[hold],
                    depth,
                    max(ROUNDS),
                )
                for rounds, logits in path.items():
                    key = (name, depth, rounds)
                    configs.setdefault(key, np.empty(420, dtype=object))[hold] = LABELS[
                        logits.argmax(1)
                    ]
    scores = {
        key: f1_score(y, preds, average="macro", labels=LABELS)
        for key, preds in configs.items()
    }

    def rank(key):
        return (scores[key], -key[2], -key[1], key[0] == "history")

    best = max(scores, key=rank)
    name, depth, rounds = best
    data.write_json(
        out / "selection.json",
        {"best": best, "oof_scores": {str(k): v for k, v in scores.items()}},
    )
    data.write_rows(
        out / "oof.jsonl",
        [
            {
                "sample_id": k,
                "fold": int(fold[i]),
                "gold": y[i],
                "baseline": LABELS[fold_logits[i].argmax()],
                "selected": configs[best][i],
            }
            for i, k in enumerate(ids[:420])
        ],
    )
    held = np.arange(420, 700)
    start = baseline_logits(text, base, y, fit_indices, held)
    predictions = {"baseline": LABELS[start.argmax(1)].tolist()}
    final = {}
    for arm, matrix in matrices.items():
        path, trees = correction_path(
            matrix[:420], y, fold_logits, matrix[held], start, depth, rounds
        )
        final[arm] = path[rounds]
        predictions[arm] = LABELS[final[arm].argmax(1)].tolist()
        joblib.dump(trees, out / (arm + "_trees.joblib"))
    # Stage2 has a second, separately labelled role only in the 560-fit comparison.
    full_y = np.array(list(y) + [data.assistant_target(r)["diagnosis"] for r in stage])
    pooled = fit_all_training(text, base, matrices, rows, meta, full_y, best, out)
    data.write_rows(
        out / "dev560fit_lock.jsonl",
        [
            {"sample_id": k, "scores": {a: v[i].tolist() for a, v in pooled.items()}}
            for i, k in enumerate(ids[560:])
        ],
    )
    panel = data.read_jsonl(PANEL)
    if (
        len(panel) != 86
        or len({r["id"] for r in panel}) != 86
        or any(r["id"] not in ids[560:] for r in panel)
    ):
        raise ValueError("Panel must contain 86 distinct development cases")
    dev_index = {k: i for i, k in enumerate(ids[560:])}
    choices = []
    for r in panel:
        j = dev_index[r["id"]]
        choice = {"sample_id": r["id"]}
        for size, scores in (
            (420, final[name][140 + j]),
            (560, pooled[name + "_560"][j]),
        ):
            for key, arms in (
                ("two", ("definitions_only", "bupt_24")),
                ("no_experience", ("definitions_only", "none")),
                ("three", ("definitions_only", "none", "bupt_24")),
            ):
                choice[f"qwen_{key}_{size}"] = choose_qwen(scores, [r[a] for a in arms])
        choices.append(choice)
    data.write_rows(out / "locked_qwen_choices.jsonl", choices)
    # Freeze the 420-fit predictions before scoring either model.
    data.write_rows(
        out / "locked_predictions.jsonl",
        [
            dict(sample_id=k, **{a: v[i] for a, v in predictions.items()})
            for i, k in enumerate(ids[420:])
        ],
    )
    refs = {
        r["sample_id"]: r["target"]["diagnosis"]
        for r in data.read_jsonl(source / data.DEV_REFERENCES)
    }
    actual = [data.assistant_target(r)["diagnosis"] for r in stage] + [
        refs[k] for k in ids[560:]
    ]
    index = {k: i for i, k in enumerate(ids[420:])}
    assert all(r["id"] in refs and refs[r["id"]] == r["gold"] for r in panel)
    report = {}
    for split, ix in (
        ("stage140", list(range(140))),
        ("dev140", list(range(140, 280))),
        ("panel86", [index[r["id"]] for r in panel]),
    ):
        target = [actual[i] for i in ix]
        preds = {a: [v[i] for i in ix] for a, v in predictions.items()}
        if split != "stage140":
            for arm, values in pooled.items():
                preds[arm] = LABELS[values[np.array(ix) - 140].argmax(1)].tolist()
        if split == "panel86":
            preds.update(
                {
                    arm: [r[arm] for r in choices]
                    for arm in choices[0]
                    if arm != "sample_id"
                }
            )
            preds["none"] = [r["none"] for r in panel]
            conf = softmax(final[name][ix], axis=1).max(1)
            for arm in ("definitions_only", "bupt_24"):
                preds[arm] = [r[arm] for r in panel]
                preds["fusion_" + arm] = [
                    llm if p < 0.5 and llm in LABELS else original
                    for p, llm, original in zip(
                        conf, preds[arm], preds[name], strict=True
                    )
                ]
                conf560 = softmax(
                    pooled[name + "_560"][np.array(ix) - 140], axis=1
                ).max(1)
                preds["fusion560_" + arm] = [
                    llm if p < 0.5 and llm in LABELS else original
                    for p, llm, original in zip(
                        conf560, preds[arm], preds[name + "_560"], strict=True
                    )
                ]
        report[split] = {a: offline.summary(target, v) for a, v in preds.items()}
        for metrics in report[split].values():
            for item in metrics["classes"].values():
                item["recall"] = (
                    item["correct"] / item["support"] if item["support"] else None
                )
        qids = [meta[420 + i]["qid"] for i in ix]
        report[split]["paired_vs_base"] = baseline_summary.paired_delta(
            qids, target, preds["baseline"], preds[name]
        )
        report[split]["paired_rule_features"] = baseline_summary.paired_delta(
            qids, target, preds["history"], preds["history_and_rule"]
        )
        if split == "panel86":
            for a, b in (
                ("definitions_only", "qwen_two_560"),
                ("bupt_24", "qwen_two_560"),
                ("qwen_no_experience_560", "qwen_three_560"),
            ):
                report[split][a + "_to_" + b] = baseline_summary.paired_delta(
                    qids, target, preds[a], preds[b]
                )
        if split != "stage140":
            report[split]["paired_560_vs_base560"] = baseline_summary.paired_delta(
                qids, target, preds["base_560"], preds[name + "_560"]
            )
        data.write_rows(
            out / (split + ".jsonl"),
            [
                dict(
                    sample_id=ids[420 + i],
                    qid=qids[j],
                    gold=target[j],
                    **{a: v[j] for a, v in preds.items()},
                )
                for j, i in enumerate(ix)
            ],
        )
    archived = {
        r["sample_id"]: r["baseline"]
        for r in data.read_jsonl(CARDS / "predictions.jsonl")
        if r["fold"] == 5
    }
    reproduction = LABELS[
        baseline_logits(text, legacy_base, y, fit_indices, np.arange(560, 700)).argmax(
            1
        )
    ]
    assert dict(zip(ids[560:], reproduction, strict=True)) == archived
    data.write_json(out / "summary.json", report)
    data.write_json(
        out / "status.json", {"status": "complete", "gpu": 0, "judge_calls": 0}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--log-card", action="store_true")
    args = parser.parse_args()
    run(args.out, args.log_card)
