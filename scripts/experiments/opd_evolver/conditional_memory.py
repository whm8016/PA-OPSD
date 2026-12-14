"""Decide whether to retrieve a diagnosis experience before a frozen tutor answers."""

import argparse
import hashlib
import itertools
import random
import re
from collections import Counter
from pathlib import Path

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.longtutor_reeval import run as ar
from scripts.experiments.opd_evolver.prepare import ACTION

ROOT = Path("outputs/pa_opsd")
TRAIN = ROOT / "opsd420_kl_review_20261209_r1/train_packet"
DEV = ROOT / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
OLD = ROOT / "opdevolver_dev86_20261208_r2"
NIGHT = ROOT / "slow_rule_night_20261210_prep_r1"
SMALL = ROOT / "replay_rule_autodl_55053_20261210_r1/returned/rule/generated"
FINAL = ROOT / "official_opsd420_55053_20261209_r1/migration_to_bupt/eval_420_r2"
SCOPES = ("shared", "leaf", "operation")
RECALL = "Recall Failure"
CARD = ROOT / "study_cards/base_card_dev140_20261210_r3/packet"
CARD_RUN = ROOT / "study_cards/base_card_dev140_autodl11436_20261210_r1/generated_140"


def checked(path, expected):
    if ar.digest(path) != expected:
        raise ValueError(f"Unexpected source: {path}")
    return path


def packet(folder, sha):
    m = ar.read_json(checked(folder / "manifest.json", sha))
    ids = m["ids"]
    rows = list(ar.rows(checked(folder / "inputs.jsonl", m["files"]["inputs.jsonl"])))
    result = {}
    for key, row in zip(ids, rows, strict=True):
        q = row["question_info"]
        identity = str(row["uid"]) + "||" + hashlib.sha256(q.encode()).hexdigest()
        if key != identity or key in result or len(row["history_info"]) != 199:
            raise ValueError("History/manifest mismatch")
        result[key] = row
    return m, result


def stem(text):
    body = text.split("\n", 1)[1].split("\n知识点:")[0]
    body = re.split(r"\n[AＡ][:：]", body)[0]
    body = re.sub(r"question_\d+-image_\d+|^(填空|单选|多选|解答)[:：]", "", body)
    return re.sub(r"\s+|\$|\d+(?:\.\d+)?", "", body)


def operation_words(body):
    # Identify an explicit requested quantity near an interrogative or a blank.
    quantity = r"(面积|周长|边数|内角和|高度|底边长|速度|路程|时间|体积|表面积|余数)"
    return set(re.findall(r"(?:求|计算|多少|几何体的)" + quantity, body)) | set(
        re.findall(quantity + r"(?:是|为|等于|有)?(?:多少|几|[。．.？?]$)", body)
    )


def evidence(row):
    q = fields(row["question_info"])
    body = stem(row["question_info"])
    terms = operation_words(body)
    grams = set(itertools.pairwise(body))
    tags = set(q["concepts"])
    selected = {scope: [] for scope in SCOPES}
    for pos, text in enumerate(row["history_info"], 1):
        h = fields(text)
        if not h["date"] or not q["date"] or h["date"] > q["date"]:
            raise ValueError("Invalid history date")
        overlap = tags.intersection(h["concepts"])
        if (
            h["date"] == q["date"]
            or not overlap
            or h["qid"] == q["qid"]
            or not h["qid"]
            or h["result"] not in ("正确", "错误")
        ):
            continue
        prior = stem(text)
        other = set(itertools.pairwise(prior))
        similarity = len(grams & other) / max(1, len(grams | other))
        leaf = q["concepts"][-1] == h["concepts"][-1]
        target_match = bool(terms & operation_words(prior))
        record = {
            "position": pos,
            "qid": h["qid"],
            "right": h["result"] == "正确",
            "days": (q["date"] - h["date"]).total_seconds() / 86400,
            "lexical_overlap": round(similarity, 4),
            "same_target": target_match,
        }
        selected["shared"].append(record)
        if leaf:
            selected["leaf"].append(record)
            if target_match or similarity >= 0.18:
                selected["operation"].append(record)
    result = {}
    for scope, matches in selected.items():
        ordered = sorted(matches, key=lambda r: (r["days"], r["position"]))
        correct = [r for r in ordered if r["right"]]
        wrong = [r for r in ordered if not r["right"]]
        result[scope] = {
            "n": len(matches),
            "right": len(correct),
            "last_right": next(iter(correct), None),
            "last_wrong": next(iter(wrong), None),
        }
    return result


def triggers(facts, scope):
    v = facts[scope]
    return (
        v["n"] >= 2
        and v["right"] / v["n"] > 0.8
        and v["last_right"] is not None
        and v["last_right"]["days"] > 4
    )


def induce(cases, gold, baseline):
    """Use training outcomes to screen observable conditions for the recall advice.

    A target hit is a potential fix. Charge every non-target in scope as collateral.
    This is a proxy, never a claim about what a prompted model actually outputs.
    """
    candidates = {}
    for scope in SCOPES:
        sources = [k for k, (_, fs) in cases.items() if triggers(fs, scope)]
        by_question = Counter()
        positives, exceptions = [], []
        for k in sources:
            value = 0
            if gold[k] == RECALL and baseline[k] != RECALL:
                positives.append(k)
                value = 1
            elif gold[k] != RECALL:
                exceptions.append(k)
                value = -1
            by_question[cases[k][0]] += value
        net = sum(by_question.values())
        robust = net - max([0, *by_question.values()])
        candidates[scope] = {
            "support": len(sources),
            "potential_fixes": positives,
            "non_target": exceptions,
            "net": net,
            "worst_drop_one_qid": robust,
            "positive_qids": sum(v > 0 for v in by_question.values()),
        }
    allowed = [
        s
        for s in SCOPES
        if candidates[s]["worst_drop_one_qid"] > 0
        and candidates[s]["positive_qids"] >= 4
    ]
    best = max(allowed, key=lambda s: candidates[s]["worst_drop_one_qid"], default=None)
    return {"scope": best, "candidates": candidates}


def score_panel(keys, rows, route, truth, plain, advice):
    if not (set(keys) == set(plain) == set(advice)) or len(set(keys)) != len(keys):
        raise ValueError("Incomplete paired answers")
    records = []
    for k in keys:
        chosen = advice[k] if route[k] else plain[k]
        records.append(
            {
                "id": k,
                "qid": fields(rows[k]["question_info"])["qid"],
                "active": route[k],
                "gold": truth[k],
                "off": plain[k],
                "always": advice[k],
                "selective": chosen,
            }
        )
    groups = {}
    for mode in ("off", "always", "selective"):
        labels = ar.LABELS
        cells = Counter(
            (r["gold"], r[mode] if r[mode] in labels else "invalid") for r in records
        )
        f1 = []
        for label in labels:
            support = sum(r["gold"] == label for r in records)
            predicted = sum(r[mode] == label for r in records)
            f1.append(2 * cells[label, label] / max(1, support + predicted))
        groups[mode] = {
            "macro_f1_four": sum(f1) / len(labels),
            "confusion": {
                g: {p: cells[g, p] for p in (*labels, "invalid")} for g in labels
            },
            "correct": sum(r[mode] == r["gold"] for r in records),
            "fixed": sum(r["off"] != r["gold"] == r[mode] for r in records),
            "lost": sum(r["off"] == r["gold"] != r[mode] for r in records),
            "classes": {
                l: [
                    sum(r["gold"] == l == r[mode] for r in records),
                    sum(r["gold"] == l for r in records),
                ]
                for l in labels
            },
        }
        by_q = {}
        for r in records:
            n, gain = by_q.get(r["qid"], (0, 0))
            delta = int(r[mode] == r["gold"]) - int(r["off"] == r["gold"])
            by_q[r["qid"]] = n + 1, gain + delta
        rand = random.Random(42)
        sims = []
        for _ in range(10000):
            draws = rand.choices(list(by_q.values()), k=len(by_q))
            sims.append(sum(d for _, d in draws) / sum(n for n, _ in draws))
        sims.sort()
        groups[mode]["delta_qid_bootstrap_95"] = [sims[249], sims[9749]]
    return records, {
        "n": len(records),
        "active": sum(r["active"] for r in records),
        "arms": groups,
    }


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    train_m, train = packet(
        TRAIN, "f19ded5411fc6b4bda4a306abecdc41c78509d27e7c84038af43ef41c4925d00"
    )
    dev_m, dev = packet(
        DEV, "4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861"
    )
    for get in (
        lambda r: r["uid"],
        lambda r: fields(r["question_info"])["qid"],
        lambda r: tuple(r["history_info"]),
        lambda r: r["question_info"].split("\n时间:")[0].strip(),
    ):
        if set(map(get, train.values())) & set(map(get, dev.values())):
            raise ValueError("Overlapping train/dev groups")
    cases = {
        k: (fields(r["question_info"])["qid"], evidence(r)) for k, r in train.items()
    }

    def labels(folder, m, file):
        return {
            k: r["diagnosis"]
            for k, r in ar.prediction_rows(
                checked(folder / file, m["files"][file]), m["ids"]
            ).items()
        }

    memory = induce(
        cases,
        labels(TRAIN, train_m, "gold.jsonl"),
        labels(TRAIN, train_m, "base.jsonl"),
    )
    scope = memory["scope"]
    facts = {k: evidence(r) for k, r in dev.items()}
    route = {k: bool(scope and triggers(fs, scope)) for k, fs in facts.items()}
    ar.write_json(out / "training_memory.json", memory)
    ar.write_rows(
        out / "decisions_before_answers.jsonl",
        ({"id": k, "active": v, "evidence": facts[k]} for k, v in route.items()),
    )
    truth = labels(DEV, dev_m, "gold.jsonl")
    plan = ar.read_json(
        checked(
            OLD / "plan.json",
            "70a6dc7d95a25d5f1d2270e59f94c7d7444522cbb09faf68b1842fb9c0837528",
        )
    )
    rule = ar.read_json(
        checked(
            OLD / "bupt/pairs_24.json",
            "dc6a956b3fa799114305faa4c0bebc600d7a107a9f9fa9d6b1c9e2fffae1c276",
        )
    )["rule"]
    archive = checked(
        OLD / "evaluate-primary/predictions.jsonl",
        "1946829d458e5684f159fb8389bf53c9d94f1a8cf3ba2606d5c3ec4a4cdef62e",
    )
    arms = {"definitions_only": {}, "bupt_24": {}}
    panel = ar.index(plan["panel"], "id")
    for r in ar.rows(archive):
        arm, k = r["arm"], r["id"]
        if arm not in arms:
            continue
        origin = panel[k]["problem"]
        public = dev[k]
        if (
            origin
            != "历史作答\n"
            + "\n\n".join(public["history_info"])
            + "\n当前题\n"
            + public["question_info"]
        ):
            raise ValueError("Archived tutor saw different history")
        expected = origin + "\n" + plan["diagnosis_definitions"]
        if arm == "bupt_24":
            expected += "\nDiagnostic experience:\n" + rule
        if (
            r["prompt"] != expected + "\n" + ACTION
            or k in arms[arm]
            or r["gold"] != truth[k]
        ):
            raise ValueError("Archived answer/condition mismatch")
        arms[arm][k] = r["prediction"]
    large, summary = score_panel(list(panel), dev, route, truth, *arms.values())
    ar.write_rows(out / "base86.jsonl", large)
    # This second archive uses its own experience, LoRA and full official output.
    ids = ar.read_json(NIGHT / "panel.json")["ids"]
    on = ar.prediction_rows(
        checked(
            SMALL / "official_opsd420/official_24.jsonl",
            "5c0ac099b8d10e7b29806a56c3d33e6772cfdd783a1990dd9415925dbcd3b2fe",
        ),
        ids,
    )
    off = ar.prediction_rows(
        checked(
            FINAL / "official_140.jsonl",
            "12370dd28176387ed12433021f81c01e8c4c3e80cc91ec6eb686bfb1dcb4398c",
        ),
        dev_m["ids"],
    )
    small, second = score_panel(
        ids,
        dev,
        route,
        truth,
        {k: off[k]["diagnosis"] for k in ids},
        {k: on[k]["diagnosis"] for k in ids},
    )
    ar.write_rows(out / "student24.jsonl", small)
    # A separate evidence-only control, full official replies from the same frozen base.
    card_plan = ar.read_json(
        checked(
            CARD / "plan.json",
            "c7592213f6aad0ae75fe16ebe1afc8295bc9ef97311659ad0973482d91c0b101",
        )
    )
    for name, sha in card_plan["files"].items():
        checked(CARD / name, sha)
    card_sha = "0f232caf188b886bca8583a9c05c751b65d32c170bfca3123df1bb90615c4f3a"
    receipt = ar.read_json(CARD_RUN / "generation.json")
    if (
        receipt["plan"] != ar.digest(CARD / "plan.json")
        or receipt["prediction"] != card_sha
        or receipt["count"] != len(dev)
        or receipt["base"]
        != "4615243560f3bbab291d506a81321565ab489c489c2a7b9b2f8569459a4c79d1"
    ):
        raise ValueError("Different study card inference settings")
    card_preds = ar.prediction_rows(
        checked(CARD_RUN / ar.BASE_NAME / "official_140.jsonl", card_sha), dev_m["ids"]
    )
    full, third = score_panel(
        dev_m["ids"],
        dev,
        route,
        truth,
        labels(DEV, dev_m, "base.jsonl"),
        {k: r["diagnosis"] for k, r in card_preds.items()},
    )
    ar.write_rows(out / "card140.jsonl", full)
    ar.write_json(
        out / "report.json",
        {
            "scope": scope,
            "base86": summary,
            "student24": second,
            "card140": third,
            "panel_overlap": len(set(panel) & set(ids)),
            "gpu": 0,
            "api_calls": 0,
            "code": ar.digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
