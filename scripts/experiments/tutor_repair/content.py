"""Use only official Content scores. Keep failures on a 1..5 range."""

from .measure import interval
from .task import *
import sys
from collections import Counter

ARMS = ["start", "live", "fixed"]
DIMS = ["history_score", "strategy_score", "coherence_score", "comprehension_score"]


def run(o, out):
    out.mkdir()
    pred = rows(o / "scores01/cases.jsonl")
    ids = [r["start"]["id"] for r in pred]
    qids = [r["start"]["q"] for r in pred]
    results = {}
    slots = {r["slot"]: r for r in [read(f) for f in (o / "attempts").glob("*.json")]}
    assert len(slots) <= 420 and set(slots) == set(range(1, len(slots) + 1))
    usage = Counter()
    logs = []
    for arm in ARMS:
        p = o / "content" / arm
        scores = rows(p / "evaluation/scores.jsonl")
        cfg = read(p / "evaluation/config.json")
        assert (
            digest(p / "responses.jsonl")
            == digest(o / "read01/result" / (arm + "_A.jsonl"))
            == cfg["sha256"][arm]
        )
        assert (
            cfg["judge"] == "deepseek-v4-flash"
            and cfg["endpoint"] == "https://myai.bupt.edu.cn/llm-gw/v1"
        )
        seen = set()
        for z in scores:
            assert z["id"] in ids and z["id"] not in seen and z["arm"] == arm
            seen.add(z["id"])
            assert all(
                1 <= z["content_scores"][k] <= 5 for k in DIMS + ["overall_score"]
            )
        calls = (
            rows(p / "evaluation/calls.jsonl")
            if (p / "evaluation/calls.jsonl").exists()
            else []
        )
        logs.extend(calls)
        for z in calls:
            assert (
                z["arm"] == arm
                and slots[z["slot"]]["arm"] == arm
                and slots[z["slot"]]["id"] == z["id"]
            )
            if z.get("usage"):
                assert z["model"] == cfg["judge"]
                usage.update(
                    {
                        k: z["usage"][k]
                        for k in ["prompt_tokens", "completion_tokens", "total_tokens"]
                    }
                )
        grades = {z["id"]: z["content_scores"] for z in scores}
        for z in grades.values():
            z["avg"] = sum(z[k] for k in DIMS) / 4
        bounds = {}
        for k in ["avg"] + DIMS + ["overall_score"]:
            s = sum(v[k] for v in grades.values())
            bounds[k] = [(s + (140 - len(scores)) * v) / 140 for v in [1, 5]]
        results[arm] = dict(
            n=len(scores),
            grade=grades,
            range=bounds,
            calls=len(calls),
            reused=sum("reused_from" in z for z in scores),
            errors=sum("error" in z for z in calls),
            missing=sorted(set(ids) - seen),
        )
    assert {r["slot"] for r in logs} == set(slots) and len(logs) == len(slots)
    comps = {}
    for arm, ref in [("live", "start"), ("live", "fixed"), ("fixed", "start")]:
        a, b = results[arm], results[ref]
        comp = {}
        for subset, valid in [
            ("all", range(140)),
            ("strict", [j for j, x in enumerate(pred) if x["start"]["strict"]]),
        ]:
            d = {}
            for k in ["avg"] + DIMS + ["overall_score"]:
                indices = [
                    j for j in valid if ids[j] in a["grade"] and ids[j] in b["grade"]
                ]
                delta = [a["grade"][ids[j]][k] - b["grade"][ids[j]][k] for j in indices]
                pair = interval(delta, [qids[j] for j in indices])
                lo, hi = [
                    sum(
                        a["grade"].get(ids[j], {}).get(k, u)
                        - b["grade"].get(ids[j], {}).get(k, 6 - u)
                        for j in valid
                    )
                    / len(valid)
                    for u in [1, 5]
                ]
                d[k] = dict(
                    n=len(indices),
                    win=pair["win"],
                    loss=pair["loss"],
                    matched=pair["pp"] / 100,
                    ci95=[x / 100 for x in pair["ci95"]],
                    p=pair["p"],
                    full=[lo, hi],
                )
            comp[subset] = d
        comps[arm + "-" + ref] = comp
    for uid, qid in zip(ids, qids, strict=True):
        add(
            out / "paired.jsonl",
            dict(
                id=uid, qid=qid, **{a: r["grade"].get(uid) for a, r in results.items()}
            ),
        )
    for v in results.values():
        del v["grade"]
    write(
        out / "summary.json",
        dict(arms=results, comparisons=comps, calls=len(logs), usage=dict(usage)),
    )
    for a, v in results.items():
        print(a, v["n"], v["calls"], v["reused"], v["range"]["avg"])
    for name, v in comps.items():
        print(name, v["all"]["avg"])
    print(len(slots), usage)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
