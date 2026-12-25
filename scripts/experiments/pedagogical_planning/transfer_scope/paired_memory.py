"""No API. Replay raw archived judgments through the pinned matching function."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openai.types.chat import ChatCompletion

from .common import go, lines, load, sha, write


def result(rows, k):
    matched = [r for r in rows if k is None or r["index"] == k]
    groups = defaultdict(list)
    for r in matched:
        groups[r["cluster"]].append(r)
    delta = np.array([sum(x["delta"] for x in block) for block in groups.values()])
    counts = np.array([len(block) for block in groups.values()])
    ix = np.random.default_rng(42).integers(len(groups), size=(10000, len(groups)))
    ci = np.quantile(delta[ix].sum(1) / counts[ix].sum(1), [0.025, 0.975])
    changed = [v for v in matched if v["changed"]]
    exact = [r for r in changed if r["missing"] == 0]
    stat = {
        "n": len(matched),
        "changed": len(changed),
        "complete": len(exact),
        "win": sum(r["delta"] == 1 for r in changed),
        "loss": sum(r["delta"] == -1 for r in changed),
        "net": int(delta.sum()),
        "rate": float(delta.sum() / counts.sum()),
        "ci95": ci.tolist(),
        "strict_win": sum(r["delta"] == 1 for r in exact),
        "strict_loss": sum(r["delta"] == -1 for r in exact),
        "bounds": [
            sum(r["delta"] - int(r.get("missing_base", False)) for r in matched),
            sum(r["delta"] + int(r.get("missing_new", False)) for r in matched),
        ],
    }
    return stat


def run(out, folder):
    from . import judge as j

    d = Path(folder)
    assert j.out.resolve() == d.resolve() and j.load(d / "config.json")["code"] == sha(
        Path(j.__file__)
    )
    assert load(d / "campus_done.json")["attempts"] == len(
        j.tasks
    ) == 174 and j.tasks == load(d / "tasks.json")
    scores = {}
    usage = Counter()
    errors = Counter()
    for i, t in enumerate(j.tasks, 1):
        base = d / "attempts" / f"{i:03}"
        rec = load(base.with_suffix(".score"))
        assert rec["slot"] == i and all(t[k] == rec[k] for k in t)
        assert load(base.with_suffix(".claim"))["slot"] == i
        if base.with_suffix(".json").exists():
            obj = ChatCompletion.model_validate_json(
                base.with_suffix(".json").read_bytes()
            )
            assert obj.model == j.g.model and not base.with_suffix(".failed").exists()
            usage.update(
                {
                    k: getattr(obj.usage, k)
                    for k in ["prompt_tokens", "completion_tokens", "total_tokens"]
                }
            )
            j.create = lambda obj=obj, **kw: obj
            replay = j.official._judge_match_with_gpt(
                j.cfg,
                task="memory:" + j.official.MEM_TYPES[t["index"]],
                query=t["q"],
                gold_answer=t["gold"],
                pred_answer=t["answer"],
            )
            assert replay == rec["ok"]
            if replay is None:
                errors["invalid"] += 1
        else:
            failure = load(base.with_suffix(".failed"))
            errors[failure["error"]] += 1
            assert rec["ok"] is None
        scores[t["id"], t["index"], t["arm"]] = rec["ok"]
    assert len(scores) == 174
    pairs = []
    for r in j.dev:
        if not r["changed"]:
            pairs.append(dict(**r, delta=0, missing=0))
            continue
        vals = []
        for index, arm in enumerate(["base", "candidate"]):
            if r["exact"][index]:
                v = True
            elif not r[arm].strip():
                v = False
            else:
                v = scores[r["id"], r["index"], arm]
            vals.append(v)
        a, b = vals
        pairs.append(
            dict(
                **r,
                base_match=a,
                new_match=b,
                missing=int(a is None) + int(b is None),
                missing_base=a is None,
                missing_new=b is None,
                delta=int(bool(b)) - int(bool(a)),
            )
        )
    lines(out / "paired.jsonl", pairs)
    stats = {
        name: result(pairs, k)
        for name, k in [("all", None), ("Q1", 0), ("Q2", 1), ("Q3", 2)]
    }
    write(
        out / "metrics.json",
        {
            "model": j.g.model,
            "endpoint": j.g.url,
            "attempts": len(scores),
            "success": 174 - sum(errors.values()),
            "errors": errors,
            "usage": usage,
            "official_aggregate": "changed pairs only. Same prediction has zero delta. Missing as incorrect and adversarial bounds.",
            "results": stats,
        },
    )
    print(stats, errors, usage)


if __name__ == "__main__":
    go(run)
