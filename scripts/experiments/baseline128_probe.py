"""Assess whether stronger teacher preferences predict better one-token branches."""
import argparse
from collections import Counter

import numpy as np

from .baseline128 import PROBE, ROOT, PANEL, read, rows, sha, dump, lines


def label(change):
    c, a = [change["judgements"][k] for k in "CA"]
    if c[4] or a[4]:
        return None
    return int(c[:5] == [0, 0, 0, 1, 0]) - int(a[:5] == [0, 0, 0, 1, 0])


def preference(candidate, public):
    # log P_C(new) - log P_C(old) at this exact prefix.
    logits = {v["token"]: v["logit"] for v in candidate["anchors"]}
    return logits[candidate["candidate"]] - logits[public["candidate"]]


def analyze():
    archive = PROBE / "p0_full01/result/scores.jsonl"
    assert sha(archive) == read(PROBE / "p0_full01/verified.json")["sha"]
    probe = rows(archive)
    assert [x["id"] for x in probe] == read(PANEL)["fit"]
    reviews = [rows(PROBE / name / "paired.jsonl") for name in ("blind02", "second_summary01")]
    for sample, one, two in zip(probe, *reviews, strict=True):
        assert sample["id"] == one["id"] == two["id"]
        for x, y in zip(one["changes"], two["changes"], strict=True):
            assert x["pos"] == y["pos"] and x["roles"] == y["roles"] and x["assign"] == y["assign"]
            p = sample["probes"][x["roles"][0]]
            assert x["pos"] == p["pos"]
            public, candidate = (p["variants"][k] for k in "AC")
            same = public["candidate"] == candidate["candidate"]
            assert same == (x["same"] or x["assign"]["A"] == x["assign"]["C"])
            votes = [0, 0] if same else [label(x), label(y)]
            yield dict(i=one["i"] + 1, qid=one["qid"], roles=x["roles"], pos=x["pos"],
                       same=same, votes=votes, margin=preference(candidate, public),
                       kl=candidate["kl"], confidence=candidate["top"][0]["p"],
                       public=public["content"], verified=candidate["content"])


def rank(items, field):
    plus = [x for x in items if x["votes"] == [1, 1]]
    minus = [x for x in items if x["votes"] == [-1, -1]]
    diff = np.subtract.outer([x[field] for x in plus], [x[field] for x in minus])
    comparisons = (diff > 0) + 0.5 * (diff == 0)
    qids, ids = np.unique([x["qid"] for x in plus + minus], return_inverse=True)
    ids = ids.ravel()
    draws = np.random.default_rng(42).multinomial(len(qids), np.full(len(qids), 1/len(qids)), size=20000)
    weights = draws[:, ids[:len(plus)], None] * draws[:, None, ids[len(plus):]]
    denom = weights.sum(axis=(1, 2))
    valid = denom > 0
    auc = (weights[valid] * comparisons).sum(axis=(1, 2)) / denom[valid]
    return dict(help=len(plus), harm=len(minus), unique_questions=len(qids),
                auc=float(comparisons.mean()), ci=np.quantile(auc, [.025, .975]).tolist(),
                valid_draws=int(valid.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    tag = parser.parse_args().tag
    assert tag.isalnum()
    dest = ROOT / "baseline128_20261222_r1" / tag
    dest.mkdir(parents=True)
    data = list(analyze())
    changed = [x for x in data if not x["same"]]
    result = dict(people=128, positions=len(data), different=len(changed),
                  votes=dict(Counter(str(x["votes"]) for x in changed)),
                  metrics={field: rank(changed, field) for field in ("margin", "confidence", "kl")},
                  seed=42, resamples=20000, gpu=0, api=0)
    lines(dest / "positions.jsonl", data)
    dump(dest / "summary.json", result)
    print(result)
