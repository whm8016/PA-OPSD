"""Strict offline replay of a completed step-transfer evaluation."""

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

from ..harness.cross_scores import KEYS, stat
from ..lesson_rank.pack import ROOT
from .metric import load, read, sha, write
from .queue import plan


def summarize(rows):
    out = {"n": len(rows), "arms": {}}
    for a in ["uniform", "system"]:
        out["arms"][a] = dict(
            **stat(rows, {a: 1}),
            valid=sum(v["scores"][v["source"][a]] is not None for v in rows),
        )
    coef = {"uniform": -1, "system": 1}
    out["effect"] = stat(rows, coef)
    ok = [v for v in rows if all(v["scores"][v["source"][a]] is not None for a in coef)]
    out["complete"] = stat(ok, coef)
    return out


def run(root, out):
    assert __debug__
    jobs, links, meta = plan(root)
    q = root / "queue02"
    m = load(q / "manifest.json")
    assert all(m[k] == v for k, v in meta.items())
    assert jobs == read(q / "jobs.jsonl") and links == read(q / "links.jsonl")
    assert (
        sha(q / "jobs.jsonl") == m["jobs_hash"]
        and sha(q / "links.jsonl") == m["links_hash"]
    )
    ev = root / "evaluation"
    cfg = load(ev / "config.json")
    protocol = m["protocol"]
    assert (
        cfg == load(root / "checked02.json")
        and cfg["queue"] == sha(q / "manifest.json")
        and cfg["script"] == sha(root / "grade02.py")
    )
    assert (
        cfg["protocol"] == protocol
        and cfg["cap"] == len(jobs) == 49
        and cfg["retries"] == 0
    )
    calls = read(ev / "calls.jsonl")
    attempts = [load(p) for p in (ev / "attempts").glob("*.json")]

    def optional(name):
        f = ev / (name + ".jsonl")
        return read(f) if f.exists() else []

    scores = optional("scores")
    failures = optional("failures")
    for records in [calls, attempts, scores + failures]:
        assert sorted(x["slot"] for x in records) == list(range(1, 50))
        for x in records:
            job = jobs[x["slot"] - 1]
            assert x["arm"] == job["arm"] and x["id"] == job["id"]
    assert len({c["response_id"] for c in calls if c.get("status") == 200}) == sum(
        c.get("status") == 200 for c in calls
    )
    source = (
        ROOT / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
    )
    sys.path.insert(0, str(source / "upstream"))
    import compute_ai_tutor_eval_metrics as grader
    import openai_helper

    assert (
        sha(Path(grader.__file__)) == protocol["scorer"]
        and sha(source / "gold.jsonl") == protocol["gold"]
    )
    gold = {
        r["_key"]: grader._norm_text(r["content"]) for r in read(source / "gold.jsonl")
    }
    by_slot = {v["slot"]: v for v in scores}
    config = grader.GradeConfig(protocol["judge"], 0, 2500, 1, False)
    stats = Counter()
    for x in calls:
        i = x["slot"]
        if x.get("status") != 200:
            assert i not in by_slot
            stats["transport_or_http"] += 1
            continue
        assert x["model"] == protocol["judge"]
        fake = NS(choices=[NS(message=NS(content=x["raw"]))])
        client = NS(chat=NS(completions=NS(create=lambda fake=fake, **kwargs: fake)))
        openai_helper._get_openai_client = lambda *_, client=client: client
        content = grader._norm_text(jobs[i - 1]["content"])
        value, why, err = grader._grade_content_with_gpt(config, content, gold[x["id"]])
        if err or value is None:
            assert i not in by_slot
            stats["parse_or_validation"] += 1
        else:
            assert value == by_slot[i]["content_scores"] and why == by_slot[i]["reason"]
            stats["confirmed"] += 1
    cache = {v["id"]: v["content_scores"] for v in scores}
    rows = []
    for v, r in zip(links, read(root / "review02/paired.jsonl"), strict=True):
        assert v["id"] == r["id"] and r["changed"] == (v["source"] == "transfer")
        rows.append(
            {
                "id": r["id"],
                "qid": r["qid"],
                "changed": r["changed"],
                "source": {"uniform": "uniform", "system": v["source"]},
                "scores": {"uniform": v["previous"], "transfer": cache.get(r["id"])},
            }
        )
    new = [v for v in rows if v["changed"]]
    assert len(new) == 49 and len(rows) == 140
    result = {
        "keys": KEYS,
        "all": summarize(rows),
        "changed": summarize(new),
        "parser": stats,
        "protocol": protocol,
        "calls": len(calls),
        "retries": 0,
        "usage": {
            k: sum((x.get("usage") or {}).get(k, 0) for x in calls)
            for k in ["prompt_tokens", "completion_tokens", "total_tokens"]
        },
        "usage_known": sum(bool(x.get("usage")) for x in calls),
    }
    out.mkdir()
    write(out / "paired.jsonl", rows)
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), "utf8"
    )
    for k in ["all", "changed"]:
        print(
            k,
            [
                [round(t[4], 4) for t in result[k]["effect"][f]]
                for f in ["bounds", "ci"]
            ],
        )
    print(stats, result["usage"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
