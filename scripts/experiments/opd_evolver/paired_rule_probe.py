"""Compare recall rules on question-held-out folds of the 420 training cases."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from scripts.experiments.opd_evolver import conditional_memory as cm

PROCEDURE = "Procedural Error"
ORIGINAL = ("shared", 0.8, 4)
RULES = [ORIGINAL] + [
    rule
    for rule in product(cm.SCOPES, (0.65, 0.8, 0.9), (1, 4, 14))
    if rule != ORIGINAL
]


def fires(facts, rule):
    scope, accuracy, days = rule
    group = facts[scope]
    last = group["last_right"]
    return bool(
        group["n"] >= 2
        and last
        and group["right"] / group["n"] > accuracy
        and last["days"] > days
    )


def select_rule(train, votes, paired):
    # Each question with both labels contributes one equally weighted contrast.
    groups = defaultdict(lambda: defaultdict(list))
    for row in train:
        groups[row["qid"]][row["gold"]].append(row["id"])
    mixed = [g for g in groups.values() if cm.RECALL in g and PROCEDURE in g]
    if paired and not mixed:
        return None, 0
    best_key = None
    best = None
    for rule in RULES:
        active = votes[rule]
        gain = sum(
            int(r["gold"] == cm.RECALL) - int(r["base"] == r["gold"])
            for r in train
            if r["id"] in active
        )
        if gain <= 0:
            continue
        key = gain
        if paired:
            key = sum(
                sum(k in active for k in g[cm.RECALL]) / len(g[cm.RECALL])
                - sum(k in active for k in g[PROCEDURE]) / len(g[PROCEDURE])
                for g in mixed
            ) / len(mixed)
            if key <= 0:
                continue
        if best_key is None or key > best_key:
            best_key, best = key, rule
    return best, len(mixed)


def replay86(out, rule):
    folder = cm.ROOT / "conditional_memory_20261211_r3"
    decisions = cm.checked(
        folder / "decisions_before_answers.jsonl",
        "97a1129fbd3a8fbda2dac01ecd1df59db27faa16699d9af275f57f1289953371",
    )
    answers = cm.checked(
        folder / "base86.jsonl",
        "2b67d9c890e3c2438cba3323f53bd8f036c04f4d362f09b001a0a6b68f0301e6",
    )
    facts = {r["id"]: r["evidence"] for r in cm.ar.rows(decisions)}
    records = []
    for row in cm.ar.rows(answers):
        public = facts[row["id"]]
        assert row["active"] == fires(public, ORIGINAL)
        active = rule is not None and fires(public, rule)
        records.append(
            {
                **row,
                "new_active": active,
                "new_advice": row["always"] if active else row["off"],
                "new_direct": cm.RECALL if active else row["off"],
                "old_direct": cm.RECALL if row["active"] else row["off"],
            }
        )
    assert len({r["id"] for r in records}) == len(records) == 86
    with (out / "archived86.jsonl").open("w", encoding="utf8") as handle:
        for row in records:
            print(json.dumps(row), file=handle)
    return {
        mode: sum(r[mode] == r["gold"] for r in records)
        for mode in (
            "off",
            "always",
            "selective",
            "new_advice",
            "old_direct",
            "new_direct",
        )
    }


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    manifest, rows = cm.packet(
        cm.TRAIN, "f19ded5411fc6b4bda4a306abecdc41c78509d27e7c84038af43ef41c4925d00"
    )

    def labels(name):
        path = cm.checked(cm.TRAIN / name, manifest["files"][name])
        return cm.ar.prediction_rows(path, manifest["ids"])

    base, gold = labels("base.jsonl"), labels("gold.jsonl")
    data, votes = [], {rule: set() for rule in RULES}
    for k, row in rows.items():
        facts = cm.evidence(row)
        qid = cm.fields(row["question_info"])["qid"]
        data.append(
            {
                "id": k,
                "qid": qid,
                "uid": row["uid"],
                "facts": facts,
                "base": base[k]["diagnosis"],
                "gold": gold[k]["diagnosis"],
            }
        )
        for rule in RULES:
            if fires(facts, rule):
                votes[rule].add(k)
        assert (k in votes[ORIGINAL]) == cm.triggers(facts, "shared")
    assert len(data) == len({r["uid"] for r in data}) == 420
    # Deterministic label-blind bucket assignment, balancing sizes by question.
    counts = Counter(r["qid"] for r in data)
    folds, sizes = {}, [0] * 5
    for q in sorted(
        counts, key=lambda q: (-counts[q], hashlib.sha256(q.encode()).digest())
    ):
        fold = sizes.index(min(sizes))
        folds[q] = fold
        sizes[fold] += counts[q]
    selected = []
    for i in range(5):
        train = [r for r in data if folds[r["qid"]] != i]
        held = [r for r in data if folds[r["qid"]] == i]
        rules = {"simple": ORIGINAL}
        for name, paired in (("net_gain", False), ("same_question", True)):
            rules[name], n_mixed = select_rule(train, votes, paired)
        selected.append({"fold": i, "rules": rules, "mixed_train_questions": n_mixed})
        for r in held:
            r["fold"] = i
            r["trigger"] = {
                name: r["id"] in votes.get(rule, ()) for name, rule in rules.items()
            }
            r["pred"] = {
                name: cm.RECALL if active else r["base"]
                for name, active in r["trigger"].items()
            }
    with (out / "rows.jsonl").open("w", encoding="utf8") as handle:
        for r in data:
            print(json.dumps(r, ensure_ascii=False), file=handle)
    report = {
        "source": manifest["files"],
        "folds": selected,
        "question_count": len(counts),
        "arms": {},
    }
    for name in ("base", "simple", "net_gain", "same_question"):
        pred = [r["base"] if name == "base" else r["pred"][name] for r in data]
        labels = cm.ar.LABELS
        counts = Counter(
            (r["gold"], p if p in labels else "invalid") for r, p in zip(data, pred)
        )
        support = Counter(r["gold"] for r in data)
        predicted = Counter(pred)
        report["arms"][name] = {
            "macro_f1": sum(
                2 * counts[l, l] / (support[l] + predicted[l]) for l in labels
            )
            / len(labels),
            "recall": {l: counts[l, l] / support[l] for l in labels},
            "confusion": {
                l: {p: counts[l, p] for p in (*labels, "invalid")} for l in labels
            },
            "fixed_vs_base": sum(
                r["base"] != r["gold"] == p for r, p in zip(data, pred)
            ),
            "lost_vs_base": sum(
                r["base"] == r["gold"] != p for r, p in zip(data, pred)
            ),
            "correct": sum(p == r["gold"] for p, r in zip(pred, data)),
            "active": sum(r["trigger"].get(name, False) for r in data),
            "by_label": {
                l: sum(p == r["gold"] == l for p, r in zip(pred, data))
                for l in cm.ar.LABELS
            },
            "correct_per_fold": [
                sum(p == r["gold"] for p, r in zip(pred, data) if r["fold"] == i)
                for i in range(5)
            ],
        }
    report["support"] = dict(Counter(r["gold"] for r in data))
    rule, _ = select_rule(data, votes, paired=True)
    report["rule_fit_all"] = rule
    report["retrospective86"] = replay86(out, rule)
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
