"""Build an offline Content scoring queue. Has no client, credential access or HTTP code."""

import hashlib
import json
import sys
from pathlib import Path


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(path):
    return [json.loads(s) for s in path.open(encoding="utf8")]


def load(path):
    return json.loads(path.read_text("utf8"))


def plan(rows, cached):
    jobs = []
    links = []
    for v in rows:
        seen = {v["A"]["text"]: "A"}
        item = {"id": v["id"], "source": {"A": "A"}, "previous": cached.get(v["id"])}
        for a in "BCD":
            text = v[a]["text"]
            if text not in seen:
                seen[text] = a
                jobs.append({"id": v["id"], "arm": a, "content": text})
            item["source"][a] = seen[text]
        links.append(item)
    return jobs, links


def build(root, analysis, dest):
    assert __debug__
    bundle = (
        root.parent
        / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
    )
    a = root.parent / "grounded_opd_bupt_20261215_r1/uniform"
    cfg = load(a / "evaluation/config.json")
    protocol = {
        "judge": "deepseek-v4-flash",
        "endpoint": "https://myai.bupt.edu.cn/llm-gw/v1",
        "temperature": 0,
        "thinking": "disabled",
        "max_tokens": 2500,
        "upstream": "ba40af3b9e976f5960c42a15a645c0e9c3a7d718",
        "scorer": "44e2106d228f6597a1ab99ff8b4b0fd715026815701d5f1a90341024de808a0a",
        "gold": sha(bundle / "gold.jsonl"),
        "ids": load(root / "config.json")["ids"],
    }
    assert all(cfg[k] == v for k, v in protocol.items())
    assert cfg["upstream"] == load(bundle / "manifest.json")["upstream_commit"]
    assert cfg["scorer"] == sha(bundle / "upstream/compute_ai_tutor_eval_metrics.py")
    assert (
        cfg["sha256"]["uniform"]
        == sha(a / "generate/responses.jsonl")
        == load(root / "config.json")["cache"]
    )
    rows = read(analysis / "paired.jsonl")
    assert len(rows) == len(cfg["ids"]) == 140 and [v["id"] for v in rows] == cfg["ids"]
    gold = {v["_key"]: v["content"] for v in read(bundle / "gold.jsonl")}
    assert gold == {v["id"]: v["reference"] for v in rows}
    answers = {
        (v["id"], "A"): v["content"] for v in read(a / "generate/responses.jsonl")
    }
    answers.update(
        {
            (v["id"], v["arm"]): v["content"]
            for v in read(root / "formal/responses.jsonl")
        }
    )
    for r in rows:
        for k in "ABCD":
            assert answers[r["id"], r[k]["source"]] == r[k]["text"]
    scores = a / "evaluation/scores.jsonl"
    cached = {
        v["id"]: v["content_scores"] for v in read(scores) if v["arm"] == "uniform"
    }
    calls = read(a / "evaluation/calls.jsonl")
    assert len(cached) == 139 and set(cached) == {
        v["id"] for v in calls if v.get("model") == cfg["judge"]
    }
    assert all(
        len(v) == 5 and all(1 <= s <= 5 for s in v.values()) for v in cached.values()
    )
    jobs, links = plan(rows, cached)
    assert len(jobs) <= 141 and len({(v["id"], v["content"]) for v in jobs}) == len(
        jobs
    )
    dest.mkdir()
    for name, values in [("jobs", jobs), ("links", links)]:
        with (dest / (name + ".jsonl")).open("x", encoding="utf8") as f:
            for x in values:
                print(json.dumps(x, ensure_ascii=False), file=f)
    receipt = {
        "protocol": protocol,
        "score_hash": sha(scores),
        "paired_hash": sha(analysis / "paired.jsonl"),
        "jobs_hash": sha(dest / "jobs.jsonl"),
        "links_hash": sha(dest / "links.jsonl"),
        "cached_A": len(cached),
        "missing_A": sorted(set(cfg["ids"]) - set(cached)),
        "calls": 0,
        "pending": len(jobs),
        "pending_by_arm": {k: sum(x["arm"] == k for x in jobs) for k in "BCD"},
        "scope": "offline preflight only",
    }
    (dest / "manifest.json").write_text(json.dumps(receipt, indent=2), "utf8")
    print(len(jobs), receipt["pending_by_arm"], "no API calls")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
