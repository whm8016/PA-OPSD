"""Offline, clustered comparisons. Reference citation agreement is a mechanism metric only."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .audit import macro, paired
from .cross import card, dump, fields, read, sha, unpack
from .learn import mentioned


def flip(qids, diff):
    scores = Counter()
    for q, d in zip(qids, diff, strict=True):
        scores[q] += int(d)
    dist = Counter({0: 1})
    for x in scores.values():
        if not x:
            continue
        nxt = Counter()
        for s, n in dist.items():
            nxt[s + x] += n
            nxt[s - x] += n
        dist = nxt
    return sum(v for s, v in dist.items() if abs(s) >= abs(sum(scores.values()))) / sum(
        dist.values()
    )


def compare(rows, a, b, key):
    x = [int(v[a][key]) for v in rows]
    y = [int(v[b][key]) for v in rows]
    return dict(
        **paired(rows, x, y), flip_p=flip([v["qid"] for v in rows], np.subtract(y, x))
    )


def measure(ids, outcomes, cur, refs, reply, tokens):
    visible = set(ids) - {cur}
    good = {q for q, r in zip(ids, outcomes, strict=True) if r == "正确"} - {cur}
    wrong = visible - good
    used = mentioned(reply) - {cur}
    exact = set(re.findall(r"\[(\d+)\]", reply)) - {cur}
    frank = next((k for k, q in enumerate(ids, 1) if q in used), None)
    return {
        "visible": ids,
        "good": sorted(good),
        "only_wrong_ids": sorted(wrong),
        "used": sorted(used),
        "any_good": bool(good),
        "retrieved": bool(refs & visible),
        "matched": bool(used & refs & visible),
        "exact_matched": bool(exact & refs & visible),
        "right_match": bool(used & refs & good),
        "only_good": bool(used) and used <= good,
        "has_good": bool(used & good),
        "wrong": bool(used & wrong),
        "outside": bool(used - visible),
        "cites": bool(used),
        "first": frank == 1,
        "last": bool(ids) and ids[-1] in used,
        "length": len(tokens),
        "cap": len(tokens) == 192,
        "empty": not reply.strip(),
    }


def load(root, arms):
    prev = root.parent / "grounded_opd_bupt_20261215_r1/uniform"
    cfg = json.loads((root / "config.json").read_text("utf8"))
    panel = read(root / "panel.jsonl")
    assert len(panel) == 700 and sha(root / "panel.jsonl") == cfg["panel"]
    old = prev / "generate/responses.jsonl"
    assert sha(old) == cfg["cache"]
    store = {("A", i): x for i, x in enumerate(read(old))}
    for phase in (["formal"] if "B" in arms else []) + (
        ["reverse"] if "R" in arms else []
    ):
        path = root / phase / "responses.jsonl"
        ok = json.loads((root / phase / "verified.json").read_text("utf8"))
        assert ok["sha"] == sha(path) and ok["binding"]["adapter"] == cfg["adapter"]
        for x in read(path):
            k = x["arm"], x["i"]
            assert k not in store and x["arm"] in arms
            store[k] = x
    index = {(r["i"], r["arm"]): r for r in panel}
    assert set(store) == {(r["source"], r["i"]) for r in panel if r["arm"] in arms}
    raw = read(root.parent / "gold_evidence_first/inputs_v1/dev_prompts.jsonl")
    target = read(root.parent / "gold_evidence_first/inputs_v1/dev_references.jsonl")
    audit = read(root.parent / "harness_release_20261216_r2/paired.jsonl")[-140:]
    rows = []
    for i, (r, t, prior) in enumerate(zip(raw, target, audit, strict=True)):
        assert r["sample_id"] == t["sample_id"] == cfg["ids"][i] == prior["id"]
        cur, h = unpack(r)
        c = fields(cur)
        assert c["qid"] == prior["qid"]
        H = list(map(fields, h))
        count = Counter(x["qid"] for x in H)
        gold = mentioned(t["target"]["content"])
        pos = [
            j
            for j, x in enumerate(H, 1)
            if count[x["qid"]] == 1
            and x["qid"] in gold - {c["qid"]}
            and x["date"] < c["date"]
            and x["result"] in ("正确", "错误")
        ]
        assert pos == prior["content"]
        refs = {H[j - 1]["qid"] for j in pos}
        record = {
            "i": i + 1,
            "id": prior["id"],
            "qid": c["qid"],
            "refs": sorted(refs),
            "strict": all(x["date"] < c["date"] for x in H),
            "gold": prior["gold"],
            "old": prior["old"],
            "released": prior["released"],
            "current": cur,
            "reference": t["target"]["content"],
        }
        assert (
            record["strict"] == (prior["ties"] == 0)
            and record["gold"] == t["target"]["diagnosis"]
        )
        prompt_hashes = {}
        for arm in arms:
            job = index[i, arm]
            reply = store[job["source"], i]
            assert (
                reply["id"] == record["id"] == job["id"]
                and reply["prediction"] == job["prediction"]
            )
            assert job["public"] == index[i, job["source"]]["public"]
            p = tuple(reply["prompt"])
            assert prompt_hashes.setdefault(p, job["source"]) == job["source"]
            entries = card(job)["可引用历史"]
            info = list(map(fields, entries))
            assert all(x in h and fields(x)["date"] < c["date"] for x in entries)
            m = measure(
                [x["qid"] for x in info],
                [x["result"] for x in info],
                c["qid"],
                refs,
                reply["content"],
                reply["tokens"],
            )
            record[arm] = dict(
                **m,
                source=job["source"],
                prediction=job["prediction"],
                text=reply["content"],
                records=entries,
                prompt_length=len(p),
            )
        rows.append(record)
    assert len(rows) == 140 and sum(bool(x["refs"]) for x in rows) == 69
    return rows


def summarize(rows, arms):
    keys = [
        "retrieved",
        "matched",
        "exact_matched",
        "right_match",
        "any_good",
        "only_good",
        "has_good",
        "wrong",
        "outside",
        "cites",
        "first",
        "last",
        "cap",
        "empty",
    ]
    results = {
        "arms": {},
        "pairs": {},
        "diagnosis": {
            k: macro(rows, [v[k] for v in rows]) for k in ("old", "released")
        },
    }
    for arm in arms:
        results["arms"][arm] = dict(
            **{k: sum(v[arm][k] for v in rows) for k in keys},
            prompt=float(np.mean([v[arm]["prompt_length"] for v in rows])),
            generated=float(np.mean([v[arm]["length"] for v in rows])),
        )
    for a, b in ["AB", "AC", "BD", "CD", "AD", "BR"]:
        if b not in arms:
            continue
        pair = results["pairs"][a + b] = {}
        for name, sub in {
            "all": rows,
            "cited": [x for x in rows if x["refs"]],
            "strict": [x for x in rows if x["strict"]],
            "strict_cited": [x for x in rows if x["strict"] and x["refs"]],
            "same_size": [
                x for x in rows if len(x[a]["visible"]) == len(x[b]["visible"])
            ],
            "both": [x for x in rows if x[a]["retrieved"] and x[b]["retrieved"]],
            "both_good": [x for x in rows if x[a]["any_good"] and x[b]["any_good"]],
        }.items():
            if not sub:
                continue
            pair[name] = {k: compare(sub, a, b, k) for k in keys}
            pair[name].update(
                changed=sum(x[a]["text"] != x[b]["text"] for x in sub),
                used_change=sum(x[a]["used"] != x[b]["used"] for x in sub),
            )
        pair["flow"] = {
            str(i) + str(j): {
                "n": len(z),
                "old": sum(x[a]["matched"] for x in z),
                "new": sum(x[b]["matched"] for x in z),
            }
            for i in (0, 1)
            for j in (0, 1)
            for z in [
                [
                    x
                    for x in rows
                    if x["refs"] and x[a]["retrieved"] == i and x[b]["retrieved"] == j
                ]
            ]
        }
    return results


def main(root, out, arms):
    assert __debug__ and arms in ("A", "ABCD", "ABCDR")
    rows = load(root, arms)
    result = summarize(rows, arms)
    out.mkdir()
    dump(out / "paired.jsonl", rows)
    (out / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=lambda x: x.item()),
        "utf8",
    )
    print(result["arms"])
    for k, v in result["pairs"].items():
        print(k, v["cited"]["matched"], v["flow"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
