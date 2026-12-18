"""Offline queue construction. Check exact binding and never resubmit a baseline."""

import json
import sys
from pathlib import Path

from ..lesson_rank.evaluate import bind
from ..lesson_rank.pack import OLD, ROOT, load, read, sha, write


def plan(root):
    prev = ROOT / "lesson_rank_20261216_r1/pack01"
    pub = read(prev / "public.jsonl")
    known, info = bind(pub, load(prev / "manifest.json"))
    source = root / "input02/public.jsonl"
    new = root / "write04/responses.jsonl"
    lock = load(new.parent / "lock.json")
    assert (
        lock["output"]
        == sha(new)
        == "ef37aab39a91338fd3124330b3bd3c2477be0ee8a0492fc43b9ba839421fe087"
    )
    assert lock["input"] == sha(source) and lock["model"] == sha(
        root / "fit02/model.json"
    )
    assert lock["policy"] == sha(Path(__file__).with_name("policy.py"))
    jobs = []
    links = []
    for x, v, r in zip(pub, read(source), read(new), strict=True):
        assert (
            x["public"] == v["public"]
            and x["id"] == v["id"] == r["id"]
            and x["texts"][0] == v["base"]
        )
        key = r["id"]
        changed = v["base"] != r["content"]
        assert changed == (r["trace"]["reason"] == "transfer")
        if changed:
            assert r["content"] not in x["texts"]
            jobs.append({"id": key, "arm": "transfer", "content": r["content"]})
        links.append(
            {
                "id": key,
                "source": "transfer" if changed else "uniform",
                "previous": known["uniform"].get(key),
            }
        )
    assert (
        len(jobs) == 49
        and len(links) == 140
        and sum(r["previous"] is None for r in links) == 1
    )
    m = {
        "protocol": info["protocol"],
        "pending": len(jobs),
        "binding": {
            "new": sha(new),
            "old": sha(OLD / "uniform/generate/responses.jsonl"),
            "scores": sha(OLD / "uniform/evaluation/scores.jsonl"),
        },
    }
    return jobs, links, m


def run(root):
    assert __debug__
    jobs, links, m = plan(root)
    out = root / "queue02"
    out.mkdir()
    write(out / "jobs.jsonl", jobs)
    write(out / "links.jsonl", links)
    m.update(jobs_hash=sha(out / "jobs.jsonl"), links_hash=sha(out / "links.jsonl"))
    (out / "manifest.json").write_text(json.dumps(m, indent=2), "utf8")
    print(m["pending"], m["binding"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
