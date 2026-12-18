"""Post-hoc assessment with original dated logs. No historical record is added to deployment."""

import json
import sys
from pathlib import Path

import numpy as np

from ..harness.audit import paired
from ..harness.cross import fields, unpack
from ..harness.cross_analysis import flip
from ..harness.cross_scores import stat, vector
from .features import BRACKET, task
from .pack import NAMES, ROOT, load, read, sha, write


def run(root, out):
    assert __debug__
    out.mkdir()
    full = ROOT / "gold_evidence_first/inputs_v1/dev_prompts.jsonl"
    bundle = (
        ROOT / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
    )
    gold = {v["_key"]: v["content"] for v in read(bundle / "gold.jsonl")}
    stats = load(root / "stats02/summary.json")
    assert stats["lock"]["choices"] == sha(root / "freeze01/choices.jsonl")
    rows = read(root / "stats02/paired.jsonl")
    answers = read(root / "pack01/public.jsonl")
    pick = read(root / "freeze01/choices.jsonl")
    cases = []
    for i, (raw, r, v, z) in enumerate(
        zip(read(full), rows, answers, pick, strict=True), 1
    ):
        assert (
            raw["sample_id"] == r["id"] == v["id"] == z["id"]
            and len(set(v["texts"])) == 6
        )
        current, before = unpack(raw)
        now = fields(current)
        assert now["qid"] == r["qid"]
        history = list(map(fields, before))
        past = [h for h in history if h["date"] < now["date"]]
        seen = {h["qid"] for h in past}
        any_time = {h["qid"] for h in history}
        good = {h["qid"] for h in past if h["result"] == "正确"}
        card = [fields(h) for h in task(v["public"])[1]]
        assert all(h in past for h in card)
        visible = {h["qid"] for h in card}
        reference = set(BRACKET.findall(gold[r["id"]])) - {r["qid"]}
        rec = {}
        for arm, t, item in zip(NAMES, v["texts"], z["items"], strict=True):
            ids = set(BRACKET.findall(t)) - {r["qid"]}
            flags = item["x"]
            score = r["scores"][arm]
            rec[arm] = {
                "refs": sorted(ids),
                "backed": flags["hist_only"],
                "wrong": flags["hist_wrong"],
                "off": flags["hist_off"],
                "earlier": bool(ids and ids <= seen),
                "full_good": bool(ids and ids <= good),
                "missing": bool(ids - seen),
                "never": bool(ids - any_time),
                "off_exists": bool(ids - visible and ids <= seen),
                "same_gold": bool(ids & reference),
                "only_bad": bool(ids & (seen - good)),
                "eq": item["eq"],
                "history": score["history_score"] if score else None,
                "mean": vector(score)[4] if score else None,
            }
            assert flags["hist_off"] == bool(ids - visible)
        r["source"]["fallback"] = (
            r["source"]["main"]
            if z["items"][0]["tier"] < z["items"][z["selection"]["main"]]["tier"]
            else "uniform"
        )
        cases.append(
            {
                "i": i,
                "id": r["id"],
                "qid": r["qid"],
                "same_time": any(h["date"] == now["date"] for h in history),
                "rec": rec,
                "source": r["source"],
            }
        )
    write(out / "audit.jsonl", cases)
    allv = [v for x in cases for v in x["rec"].values()]
    keys = [
        "backed",
        "wrong",
        "off",
        "earlier",
        "full_good",
        "missing",
        "never",
        "off_exists",
        "same_gold",
        "only_bad",
    ]

    def counts(group):
        valid = [x for x in group if x["mean"] is not None]
        return dict(
            n=len(group),
            valid=len(valid),
            high_hist=sum(x["history"] >= 4 for x in valid),
            high_mean=int(sum(x["mean"] >= 4 for x in valid)),
            **{k: sum(x[k] for x in group) for k in keys},
        )

    data = {
        "input": sha(full),
        "counts": {"all": counts(allv)},
        "differences": {},
        "subsets": {},
        "matched": {},
    }
    for arm in [*NAMES, "main", "rank", "fallback"]:
        data["counts"][arm] = counts([x["rec"][x["source"][arm]] for x in cases])
    for k in keys:
        data["subsets"][k] = counts([x for x in allv if x[k]])
        matched = []
        for x in cases:
            groups = [
                [
                    v["history"]
                    for v in x["rec"].values()
                    if v[k] == flag and v["history"] is not None
                ]
                for flag in [1, 0]
            ]
            if all(groups):
                matched.append([x["qid"], np.mean(groups[0]) - np.mean(groups[1])])
        if matched:
            q, j = np.unique([t[0] for t in matched], return_inverse=True)
            d = np.array([t[1] for t in matched])
            w = np.random.default_rng(42).multinomial(
                len(q), [1 / len(q)] * len(q), size=10000
            )
            data["matched"][k] = {
                "n": len(d),
                "clusters": len(q),
                "diff": float(d.mean()),
                "ci": np.quantile(
                    (w @ np.bincount(j, weights=d)) / (w @ np.bincount(j)),
                    [0.025, 0.975],
                ).tolist(),
            }
    for arm in ["main", "fallback"]:
        for k in keys:
            a, b = [
                [x["rec"][x["source"][method]][k] for x in cases]
                for method in ["uniform", arm]
            ]
            data["differences"][arm + "_" + k] = dict(
                **paired(cases, a, b),
                p=flip(
                    [x["qid"] for x in cases],
                    np.subtract(np.array(b, int), np.array(a, int)),
                ),
            )
    for title, cond in {
        "gained": lambda a, b: not a and b,
        "kept": lambda a, b: a and b,
        "lost": lambda a, b: a and not b,
        "neither": lambda a, b: not a and not b,
    }.items():
        part = [
            r
            for r, x in zip(rows, cases, strict=True)
            if cond(
                x["rec"]["uniform"]["backed"], x["rec"][x["source"]["main"]]["backed"]
            )
        ]
        data[title] = stat(part, {"main": 1, "uniform": -1})
    data["fallback"] = stat(rows, {"fallback": 1, "uniform": -1})
    data["switch"] = sum(x["source"]["fallback"] != "uniform" for x in rows)
    data["oracle"] = {}
    complete = [
        x["rec"] for x in cases if all(v["mean"] is not None for v in x["rec"].values())
    ]
    for k in ["uniform", "main", "max", "max_backed"]:
        scores = []
        for v, x in zip(cases, rows, strict=True):
            if not all(x["scores"].values()):
                continue
            if k in ["max", "max_backed"]:
                vals = [
                    a["mean"] for a in v["rec"].values() if k == "max" or a["backed"]
                ]
                if not vals:
                    continue
                scores.append(max(vals))
            else:
                scores.append(v["rec"][x["source"][k]]["mean"])
        data["oracle"][k] = {"n": len(scores), "mean": float(np.mean(scores))}
    assert len(complete) == data["oracle"]["main"]["n"]
    (out / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), "utf8"
    )
    print(data["counts"]["all"], data["differences"]["main_backed"], data["oracle"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
