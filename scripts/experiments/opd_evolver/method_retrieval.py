"""Compare unsupervised history retrieval against the existing 84 method annotations."""

import argparse
import math
import runpy
from collections import Counter
from datetime import datetime
from itertools import pairwise
from pathlib import Path

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.longtutor_reeval import run as ar
from scripts.experiments.opd_evolver import conditional_memory as mem


def ranked(row, limit=3):
    current = fields(row["question_info"])
    query = set(pairwise(mem.stem(row["question_info"])))
    tags = set(current["concepts"])
    candidates = []
    df = Counter()
    for i, text in enumerate(row["history_info"], 1):
        old = fields(text)
        if (
            old["date"] is None
            or current["date"] is None
            or old["date"] > current["date"]
        ):
            raise ValueError("Invalid time")
        if (
            old["date"] == current["date"]
            or old["qid"] == current["qid"]
            or not old["qid"]
            or old["result"] not in ("正确", "错误")
        ):
            continue
        terms = Counter(pairwise(mem.stem(text)))
        df.update(terms.keys())
        oldtags = set(old["concepts"])
        overlap = len(tags & oldtags) / max(1, len(tags | oldtags))
        candidates.append((i, old["qid"], old["date"], overlap, terms))
    n = len(candidates)
    avg_len = sum(t.total() for *_, t in candidates) / max(1, n)
    lexical, by_tag = [], []
    for i, qid, when, overlap, terms in candidates:
        norm = 1.2 * (0.25 + 0.75 * terms.total() / max(1, avg_len))
        weight = sum(
            math.log1p((n - df[t] + 0.5) / (df[t] + 0.5))
            * terms[t]
            * 2.2
            / (terms[t] + norm)
            for t in sorted(query & terms.keys())
        )
        if weight > 0:
            lexical.append((weight, when, -i, qid))
        if overlap > 0:
            by_tag.append((overlap, when, -i, qid))

    def top(scores):
        hits = {}
        for score, _when, neg, qid in sorted(scores, reverse=True):
            hits.setdefault(qid, {"qid": qid, "position": -neg, "score": score})
            if len(hits) == limit:
                break
        return list(hits.values())

    tag_rank, text_rank = top(by_tag), top(lexical)
    combined = {}
    for index in range(limit):
        for ranking in (text_rank, tag_rank):
            if index < len(ranking):
                record = ranking[index]
                combined.setdefault(record["qid"], record)
    return {
        "knowledge_overlap": tag_rank,
        "bm25": text_rank,
        "alternating": list(combined.values())[:limit],
    }


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    _, train = mem.packet(
        mem.TRAIN, "f19ded5411fc6b4bda4a306abecdc41c78509d27e7c84038af43ef41c4925d00"
    )
    source = mem.ROOT / "diagnostic_evidence_examples_20261210_r1/证据标注.jsonl"
    mem.checked(
        source, "5a224627e65a750e1841b1b10a4c6955b8a1ef8740a7f1e66216ffc5c59afe3a"
    )
    examples = ar.index(ar.rows(source), "key")
    if len(examples) != 84 or not examples.keys() <= train.keys():
        raise ValueError("Wrong annotation cohort")

    def evaluate(key, qid, positions):
        result = ranked(train[key])
        return {
            "id": key,
            "current_qid": qid,
            "annotated_positions": sorted(positions),
            "ranked": result,
            "matches": {
                name: [h["position"] in positions for h in hits]
                for name, hits in result.items()
            },
        }

    def counts(items):
        return {
            name: {
                k: sum(any(r["matches"][name][:k]) for r in items) for k in (1, 2, 3)
            }
            for name in ("knowledge_overlap", "bm25", "alternating")
        }

    def budgets(items):
        enough = [r for r in items if all(len(h) == 3 for h in r["matches"].values())]
        return {
            "all_methods_have_three": len(enough),
            "hits_on_common_three": counts(enough),
            "returned_lengths": {
                name: dict(Counter(len(r["matches"][name]) for r in items))
                for name in ("knowledge_overlap", "bm25", "alternating")
            },
        }

    records = []
    for key, item in examples.items():
        row = train[key]
        ref = {str(t["history_id"]) for t in item["targets"]}
        when = fields(row["question_info"])["date"]
        eligible = {
            f["qid"]
            for f in map(fields, row["history_info"])
            if f["date"] < when and f["result"] in ("正确", "错误")
        }
        if (
            not ref
            or ref - eligible
            or fields(row["question_info"])["qid"] != str(item["current_id"])
        ):
            raise ValueError("Unexpected method annotation")
        positions = set()
        for target in item["targets"]:
            f = fields(target["source"])
            if (
                f["qid"] != str(target["history_id"])
                or f["result"] != target["result"]
                or f["date"] != datetime.fromisoformat(target["when"])
            ):
                raise ValueError("Reference metadata differs from source text")
            matches = [
                i for i, t in enumerate(row["history_info"], 1) if t == target["source"]
            ]
            if len(matches) != 1 or fields(target["source"])["date"] >= when:
                raise ValueError("Ambiguous referenced attempt")
            positions.add(matches[0])
        records.append(evaluate(key, item["current_id"], positions))
    ar.write_rows(out / "rows.jsonl", records)
    excluded = {str(r["current_qid"]) for r in records}
    cited = mem.checked(
        mem.ROOT / "strict_history_pair_train420_20261210_r2/citation_targets.jsonl",
        "255c0d51081f50cbd2803da461834fc80fe2af4589e92bf3714c1dbf277ec07c",
    )
    refs = ar.index(ar.rows(cited), "id")
    if refs.keys() != train.keys():
        raise ValueError("Reason references belong to another cohort")
    others = []
    for key, item in refs.items():
        if str(item["current_qid"]) in excluded or not item["positive_history"]:
            continue
        raw = train[key]["history_info"]
        positions = set()
        for target in item["positive_history"]:
            i = target["position_1based"]
            if not 1 <= i <= len(raw) or raw[i - 1] != target["text"]:
                raise ValueError("Reason citation mismatch")
            positions.add(i)
        others.append(evaluate(key, item["current_qid"], positions))
    ar.write_rows(out / "other_question_citations.jsonl", others)
    dev_m, dev = mem.packet(
        mem.DEV, "4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861"
    )
    predictions = {k: ranked(row) for k, row in dev.items()}
    ar.write_rows(
        out / "dev140_before_references.jsonl",
        ({"id": k, "ranked": r} for k, r in predictions.items()),
    )
    parser_file = mem.checked(
        cited.with_name("citations.py"),
        "470cd87f25f7b102d0dec854029b6806dd0a4cbbd4a7f4df341423d041556c18",
    )
    mentioned = runpy.run_path(str(parser_file))["mentioned"]
    gold = ar.prediction_rows(
        mem.checked(mem.DEV / "gold.jsonl", dev_m["files"]["gold.jsonl"]), dev_m["ids"]
    )
    dev_rows = []
    for k, row in dev.items():
        current = fields(row["question_info"])
        history = list(map(fields, row["history_info"]))
        freq = Counter(h["qid"] for h in history)
        citations = mentioned(gold[k]["reason"])
        positions = {
            i
            for i, h in enumerate(history, 1)
            if h["qid"] in citations
            and freq[h["qid"]] == 1
            and h["qid"] != current["qid"]
            and h["date"] < current["date"]
            and h["result"] in ("正确", "错误")
        }
        dev_rows.append(
            {
                "id": k,
                "current_qid": current["qid"],
                "annotated_positions": sorted(positions),
                "matches": {
                    name: [h["position"] in positions for h in hits]
                    for name, hits in predictions[k].items()
                },
            }
        )
    ar.write_rows(out / "dev140_citations.jsonl", dev_rows)
    ar.write_json(
        out / "summary.json",
        {
            "n": len(records),
            "qids": len({r["current_qid"] for r in records}),
            "counts": counts(records),
            "budgets": budgets(records),
            "other_question_citations": {
                "n": len(others),
                "qids": len({r["current_qid"] for r in others}),
                "counts": counts(others),
                "budgets": budgets(others),
                "source": ar.digest(cited),
            },
            "source": ar.digest(source),
            "dev140": {
                "all": len(dev_rows),
                "with_reference": sum(bool(r["annotated_positions"]) for r in dev_rows),
                "counts": counts(dev_rows),
                "budgets": budgets(dev_rows),
                "missing_reference_is_unassessable": True,
            },
            "implementation": ar.digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
