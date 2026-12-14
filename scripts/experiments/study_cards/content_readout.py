"""Offline diagnostics for paired Content generations. No external scoring."""

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .content_compare import ARMS, data, export, packet_rows, panel


def rouge_l(pred, ref):
    def chars(s):
        return [c for c in s.casefold() if c.isalnum()]

    a, b = chars(pred), chars(ref)
    prev = [0] * (len(b) + 1)
    for i in a:
        curr = [0]
        for j, c in enumerate(b):
            curr.append(prev[j] + 1 if i == c else max(prev[j + 1], curr[-1]))
        prev = curr
    return 2 * prev[-1] / max(1, len(a) + len(b))


def run(packet, root, phase, refs, out):
    # Bind all IDs, model arms, packet, phases before consulting held-out references.
    export(packet, root, phase)
    rows = panel(packet_rows(packet, "dev"), phase)
    ref_rows = data.read_jsonl(refs)
    gold = {r["sample_id"]: r["target"] for r in ref_rows}
    if len(gold) != len(ref_rows) or set(gold) != {
        r["id"] for r in packet_rows(packet, "dev")
    }:
        raise ValueError("Reference panel mismatch")
    out.mkdir(parents=True, exist_ok=False)
    stats, examples = {}, []
    for arm in ARMS:
        answers = data.read_jsonl(root / arm / "generate/responses.jsonl")
        pairs = []
        for row, ans in zip(rows, answers, strict=True):
            text = ans["content"]
            turns = row["public"][1]["content"]
            question, card = turns.split("学情记录\n", 1)
            qid = re.search(r"\[(\d+)\]", question)[1]
            allowed = set(re.findall(r"\[(\d+)\]", card))
            mentioned = set(re.findall(r"\[(\d+)\]", text)) - {qid}
            pairs.append(
                {
                    "id": row["id"],
                    "qid": qid,
                    "diagnosis": row["prediction"],
                    "gold": gold[row["id"]]["diagnosis"],
                    "rouge_l": rouge_l(text, gold[row["id"]]["content"]),
                    "empty": not text.strip(),
                    "tokens": len(ans["tokens"]),
                    "explicit_citations": sorted(mentioned),
                    "citations_outside_card": sorted(mentioned - allowed),
                }
            )
        examples.extend(dict(arm=arm, **p) for p in pairs)
        stats[arm] = {
            "rows": len(pairs),
            "mean_rouge_l": float(np.mean([p["rouge_l"] for p in pairs])),
            "empty": sum(p["empty"] for p in pairs),
            "at_token_limit": sum(p["tokens"] == 192 for p in pairs),
            "cited_rows": sum(bool(p["explicit_citations"]) for p in pairs),
            "outside_card_rows": sum(bool(p["citations_outside_card"]) for p in pairs),
            "mean_tokens": float(np.mean([p["tokens"] for p in pairs])),
        }
    n = len(rows)
    scores = {
        arm: np.array([p["rouge_l"] for p in examples if p["arm"] == arm])
        for arm in ARMS
    }
    qids = [p["qid"] for p in examples[:n]]
    unique = sorted(set(qids))
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(unique), [1 / len(unique)] * len(unique), size=10000)
    counts = np.array([qids.count(q) for q in unique])
    for arm in ARMS:
        for control in ("base", "jsd"):
            diff = scores[arm] - scores[control]
            totals = np.array([diff[np.array(qids) == q].sum() for q in unique])
            stats[arm][f"rouge_delta_ci95_vs_{control}"] = np.quantile(
                (weights @ totals) / (weights @ counts), [0.025, 0.975]
            ).tolist()
    data.write_rows(out / "per_item.jsonl", examples)
    data.write_json(
        out / "summary.json",
        {
            "arms": stats,
            "phase": phase,
            "unique_questions": len(unique),
            "support": Counter(p["gold"] for p in examples[:n]),
            "references_sha": data.digest(refs),
            "api_calls": 0,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("packet", "root", "refs", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--phase", choices=["short", "pilot", "extended", "formal"], required=True
    )
    a = p.parse_args()
    run(a.packet, a.root, a.phase, a.refs, a.out)
