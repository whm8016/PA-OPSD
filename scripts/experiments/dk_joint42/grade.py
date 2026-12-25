"""A and B share one capped ledger. Compare normalized official requests before reusing scores."""

import hashlib
import random
import sys

from ..dk_teacher128 import grade as original
from ..opd_evolution_research import content_deck as deck
from . import ARMS, OLD, R, dump, hidden, load, read, rows, sha
from .checks import verify

D = R / "content"
C = D / "calls"


def inputs(sc, refs):
    pair = read(R / "formal_pair.json")
    out = {}
    for arm in ARMS:
        job = R / pair["tags"][arm]
        assert sha(job / "verified.json") == pair["sha"][arm]
        verify(job, arm, False)
        out[arm] = original.bind(arm, sc, refs, job=job, directory=D, loader=load)
    assert len(out["a"]) == len(out["b"]) == 140
    return out


def prior(sc, refs):
    cfg = read(OLD / "content/config.json")
    assert cfg == dict(
        commit=deck.UPSTREAM,
        sha=deck.GRADER,
        helper=deck.HELPER,
        gold=deck.REFERENCE,
        model=deck.MODEL,
        url=deck.GATEWAY,
        temperature=0,
        max_tokens=2500,
        authorized=600,
        extra_cap=40,
    )
    ref = {x["_key"]: sc._norm_text(x["content"]) for x in refs}
    cache = {}
    for x in rows(R / "baseline.jsonl"):
        assert (
            x["key"]
            == hashlib.sha256((x["id"] + "\n" + x["content"]).encode()).hexdigest()
        )
        key = deck.bind(sc, sc._norm_text(x["content"]), ref[x["id"]])
        assert key
        cache[(x["id"], key)] = dict(
            scores=x["scores"], origin="joint42", source=x["key"]
        )
    assert len(cache) == 140
    for arm in original.ARMS:
        for j in rows(OLD / "content" / (arm + ".jsonl")):
            s = original.last(j)
            assert j["gold"] == ref[j["id"]] and j["key"] == s["key"]
            if s["scores"] and j["key"]:
                assert j["key"] == deck.bind(sc, j["pred"], j["gold"])
                cache.setdefault(
                    (j["id"], j["key"]),
                    dict(scores=s["scores"], origin="earlier128", source=j["slot"]),
                )
    return cache


def schedule(groups, cache):
    rng = random.Random(42)
    pairs = list(zip(groups["a"], groups["b"], strict=True))
    rng.shuffle(pairs)
    queue = []
    aliases = {}
    for a, b in pairs:
        assert a["id"] == b["id"] and a["gold"] == b["gold"]
        for j in rng.sample([a, b], 2):
            k = (j["id"], j["key"])
            if k in cache:
                aliases[j["slot"]] = dict(**cache[k], key=j["key"])
            else:
                queue.append(j)
                if j["key"]:
                    cache[k] = dict(origin="same_request", source=j["slot"])
    assert len(queue) + len(aliases) == 2 * len(pairs)
    return queue, aliases


def batches(sc, refs):
    alljobs = inputs(sc, refs)
    jobs, aliases = schedule(alljobs, prior(sc, refs))
    record = dict(
        aliases=aliases,
        requests=[j["slot"] for j in jobs],
        primary="b-a",
        seed=42,
        aligned_at="same id and same original grading messages",
    )
    assert len(jobs) <= 280
    if not (D / "schedule.json").exists():
        dump(D / "schedule.json", record)
    assert read(D / "schedule.json") == record
    print("distinct uncached", len(jobs), "reused", len(aliases))
    yield "paired", jobs


def result(j, by, aliases):
    name = j["slot"]
    if name in aliases:
        cached = aliases[name]
        assert j["key"] == cached["key"]
        if cached["origin"] == "same_request":
            source = by[cached["source"]]
            assert (
                source["slot"] not in aliases
                and j["id"] == source["id"]
                and source["key"] == j["key"]
            )
            return dict(cached, scores=original.last(source, C).get("scores"))
        return cached
    s = original.last(j, C)
    if s:
        assert s["slot"] == name and j["key"] == s["key"]
    return dict(s, origin="this_round")


def main():
    hidden()
    plan = read(R / "plan.json")
    assert plan["content_max"] == 300 and plan["retry_max"] == 20
    assert read(R / "formal_pair.json")["matched"]
    if sys.argv[1:] == ["dry"]:
        D.mkdir(exist_ok=True)
        print("offline only", sum(len(jobs) for k, jobs in batches(*deck.source())))
    else:
        assert sys.argv[1:] == ["score"]
        original.execute(D, 300, 20, batches)


if __name__ == "__main__":
    main()
