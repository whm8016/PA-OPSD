"""Induce one citable exception to the frozen recall gate; evaluate before prompting."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts.experiments.opd_evolver import conditional_memory as cm
from scripts.experiments.opd_evolver.paired_rule_probe import PROCEDURE, fires

OLD = cm.ROOT / "paired_rule_probe_20261211_r2/rows.jsonl"
STAGE = cm.ROOT / "gold_evidence_first/inputs_v1/stage2.jsonl"
GATE = ("shared", 0.65, 4)


def public(row):
    current = cm.fields(row["question_info"])
    facts = cm.evidence(row)
    # All evidence positions are in the unmodified official student history.
    signals = {}
    for scope in cm.SCOPES:
        source = facts[scope]
        for outcome in ("right", "wrong"):
            record = source["last_" + outcome]
            if record:
                signals[f"{scope}/{outcome}/present"] = [record["position"]]
                for days in (1, 4, 14):
                    if record["days"] <= days:
                        signals[f"{scope}/{outcome}/within_{days}d"] = [
                            record["position"]
                        ]
        right, wrong = source["last_right"], source["last_wrong"]
        if right and wrong and right["days"] != wrong["days"]:
            latest = "right" if right["days"] < wrong["days"] else "wrong"
            signals[f"{scope}/most_recent/{latest}"] = [
                right["position"],
                wrong["position"],
            ]
    past = []
    for i, text in enumerate(row["history_info"], 1):
        h = cm.fields(text)
        if (
            h["date"] < current["date"]
            and h["qid"] != current["qid"]
            and h["result"] in ("正确", "错误")
        ):
            past.append((h["date"], i, h["result"] == "正确"))
    past.sort(reverse=True)
    # Evaluate a window only when all its records exist. Save actual source positions.
    for size in (5, 20):
        window = past[:size]
        if len(window) == size:
            correct = sum(x[2] for x in window)
            for cut in (0.5, 0.8):
                level = "high" if correct / size > cut else "low"
                signals[f"recent_{size}/{level}/{cut}"] = [x[1] for x in window]
    return {"qid": current["qid"], "gate": fires(facts, GATE), "signals": signals}


def fit(cases):
    gated = [r for r in cases if r["gate"]]
    groups = defaultdict(lambda: defaultdict(list))
    for r in gated:
        groups[r["qid"]][r["gold"]].append(r)
    mixed = [g for g in groups.values() if PROCEDURE in g and cm.RECALL in g]
    options = []
    for signal in sorted({s for r in gated for s in r["signals"]}):
        differences = []
        for g in mixed:
            rates = [
                sum(signal in r["signals"] for r in g[label]) / len(g[label])
                for label in (PROCEDURE, cm.RECALL)
            ]
            differences.append(rates[0] - rates[1])
        changes = Counter()
        for r in gated:
            if signal in r["signals"]:
                changes[r["qid"]] += int(r["gold"] == PROCEDURE) - int(
                    r["gold"] == cm.RECALL
                )
        robust = sum(changes.values()) - max([0, *changes.values()])
        if robust > 0 and sum(x > 0 for x in differences) >= 2 and sum(differences) > 0:
            options.append((robust, sum(differences) / len(mixed), signal))
    options.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return options[0][2] if options else None


def apply(public_row, signal):
    if public_row["gate"] and signal in public_row["signals"]:
        return {
            "changed": True,
            "signal": signal,
            "positions": public_row["signals"][signal],
        }
    return {"changed": False, "signal": signal, "positions": []}


def score(rows):
    changed = [r for r in rows if r["changed"]]
    gold = Counter(r["gold"] for r in changed)
    return {
        "n": len(rows),
        "gated": sum(r["gate"] for r in rows),
        "changed": len(changed),
        "fixed": gold[PROCEDURE],
        "lost": gold[cm.RECALL],
        "net": gold[PROCEDURE] - gold[cm.RECALL],
        "changed_questions": len({r["qid"] for r in changed}),
        "changed_gold": dict(gold),
    }


def stage_public(record):
    text = record["messages"][1]["content"]
    h, marker, rest = text.removeprefix("### INTERACTION HISTORY\n").partition(
        "\n\n### CURRENT QUESTION\n"
    )
    q, marker2, _ = rest.partition("\n\n### MEMORY QUERIES\n")
    history = re.split(r"\n\n(?=\[\d+\]\n)", h)
    uid, sha = record["sample_id"].split("||")
    if (
        not marker
        or not marker2
        or len(history) != 199
        or hashlib.sha256(q.encode()).hexdigest() != sha
    ):
        raise ValueError("Stage prompt boundary mismatch")
    return uid, {"question_info": q, "history_info": history}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    m, source = cm.packet(
        cm.TRAIN, "f19ded5411fc6b4bda4a306abecdc41c78509d27e7c84038af43ef41c4925d00"
    )
    prior = cm.ar.index(
        cm.ar.rows(
            cm.checked(
                OLD, "0ce39933f4f1aa4ba0f3a2dc1497f179002bcab44ad3afe3ca724b76ac68483c"
            )
        ),
        "id",
    )
    cases = []
    for key, row in source.items():
        facts = public(row)
        ref = prior[key]
        if (facts["gate"], facts["qid"]) != (
            ref["trigger"]["same_question"],
            ref["qid"],
        ):
            raise ValueError("Different baseline")
        cases.append(dict(facts, id=key, gold=ref["gold"], fold=ref["fold"]))
    oof = []
    for fold in range(5):
        train = [r for r in cases if r["fold"] != fold]
        held = [r for r in cases if r["fold"] == fold]
        assert not {r["qid"] for r in train} & {r["qid"] for r in held}
        rule = fit(train)
        oof.extend(dict(r, **apply(r, rule)) for r in held)
    cm.ar.write_rows(out / "folds.jsonl", oof)
    rule = fit(cases)
    cm.ar.write_json(
        out / "rule.json",
        {"rule": rule, "train_manifest": m["files"], "oof": score(oof)},
    )
    stage = list(
        cm.ar.rows(
            cm.checked(
                STAGE,
                "a25f48e61e7eccdf0f8222943b8bd4c3703fd71442a31bfcfefcc88793415c10",
            )
        )
    )
    seen_q = {r["qid"] for r in cases}
    seen_uid = {k.split("||")[0] for k in source}
    seen_stems = {
        r["question_info"].split("\n", 1)[1].split("\n知识点:")[0].strip()
        for r in source.values()
    }
    seen_hist = {tuple(r["history_info"]) for r in source.values()}
    locked = []
    for record in stage:
        uid, row = stage_public(record)
        facts = public(row)
        stem = row["question_info"].split("\n", 1)[1].split("\n知识点:")[0].strip()
        if (
            facts["qid"] in seen_q
            or uid in seen_uid
            or stem in seen_stems
            or tuple(row["history_info"]) in seen_hist
        ):
            continue
        locked.append(dict(facts, id=record["sample_id"], **apply(facts, rule)))
    cm.ar.write_rows(out / "before_labels.jsonl", locked)
    targets = {
        r["sample_id"]: json.loads(r["messages"][2]["content"])["diagnosis"]
        for r in stage
    }
    locked = list(cm.ar.rows(out / "before_labels.jsonl"))
    assert (
        len({r["id"] for r in locked}) == len(locked)
        and len(oof) == len(set(m["ids"])) == 420
    )
    scored = [dict(r, gold=targets[r["id"]]) for r in locked]
    cm.ar.write_rows(out / "stage_scored.jsonl", scored)
    cm.ar.write_json(
        out / "summary.json",
        {
            "rule": rule,
            "train_oof": score(oof),
            "stage_unseen": score(scored),
            "stage_input": len(stage),
            "stage_excluded": len(stage) - len(scored),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
