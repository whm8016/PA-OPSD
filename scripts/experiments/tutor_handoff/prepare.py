"""Local only. Pin the exact drafts, scorer and reference hashes without loading credentials."""

from pathlib import Path
from hashlib import sha256
from collections import Counter
import sys
from .pack import digest, rows, load, write, dump, ROOT, G, salt
from .model import cut, options

BUNDLE = ROOT / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
METHODS = ["full", "live3", "fixed3", "static", "ask110"]
DIMS = ["history_score", "strategy_score", "coherence_score", "comprehension_score"]


def code(uid, t):
    return sha256((uid + "\n" + t).encode("utf8")).hexdigest()


def run(out):
    out.mkdir()
    root = out.parent
    for folder in ["pack02", "fit01"]:
        for k, h in load(root / folder / "lock.json").items():
            assert digest(Path(k)) == h
    lock = load(G / "evaluation/config.json")
    base = G / "generate/responses.jsonl"
    assert lock["sha256"]["uniform"] == digest(base)
    assert (
        lock["scorer"]
        == digest(BUNDLE / "upstream/compute_ai_tutor_eval_metrics.py")
        == "44e2106d228f6597a1ab99ff8b4b0fd715026815701d5f1a90341024de808a0a"
    )
    assert (
        lock["upstream"]
        == load(BUNDLE / "manifest.json")["upstream_commit"]
        == "ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
    )
    assert lock["gold"] == digest(BUNDLE / "gold.jsonl")
    assert (
        lock["endpoint"] == "https://myai.bupt.edu.cn/llm-gw/v1"
        and lock["judge"] == "deepseek-v4-flash"
    )
    assert (lock["max_tokens"], lock["temperature"], lock["thinking"]) == (
        2500,
        0,
        "disabled",
    )
    gold = {v["_key"]: v["content"] for v in rows(BUNDLE / "gold.jsonl")}
    assert gold == {
        v["sample_id"]: v["target"]["content"]
        for v in rows(ROOT / "gold_evidence_first/inputs_v1/dev_references.jsonl")
    }
    texts = rows(base)
    assert [r["id"] for r in texts] == lock["ids"] and len(set(lock["ids"])) == 140
    old = [r for r in rows(G / "evaluation/scores.jsonl") if r["arm"] == "uniform"]
    assert len(old) == len(set(r["id"] for r in old)) == 139
    cached = {r["id"]: r["content_scores"] for r in old}
    original = [r for r in rows(root / "pack02/all.jsonl") if r["arm"] == "joint42"]
    picks = [
        r for r in rows(root / "fit01/1216/choices.jsonl") if r["arm"] == "joint42"
    ]
    items = {}
    plans = []
    for i, (r, p, x) in enumerate(zip(original, picks, texts, strict=True), 1):
        uid = x["id"]
        assert (
            i == r["i"] == p["i"]
            and uid in gold
            and r["t"] == x["content"]
            and p["q"] == r["q"]
        )
        actions = {}
        for m in METHODS:
            b = p["picks"][m]
            assert b in options(r)
            t = cut(r, b)
            if r["image"] or m == "full":
                assert t == x["content"]
            assert t and x["content"].startswith(t)
            h = code(uid, t)
            item = items.setdefault(
                h,
                dict(
                    i=i,
                    id=uid,
                    content=t,
                    hash=h,
                    methods=[],
                    score=cached.get(uid) if t == x["content"] else None,
                ),
            )
            assert item["content"] == t and item["id"] == uid
            item["methods"].append(m)
            actions[m] = h
        plans.append(dict(i=i, q=r["q"], image=r["image"], actions=actions))
    todo = [r for r in items.values() if r["score"] is None]
    assert len(todo) == 163 and sum("full" in r["methods"] for r in todo) == 1
    assert all(
        all(1 <= s[d] <= 5 for d in DIMS + ["overall_score"]) for s in cached.values()
    )
    write(out / "plan.jsonl", plans)
    write(
        out / "texts.jsonl", sorted(items.values(), key=lambda r: salt(1216, r["hash"]))
    )
    dump(
        out / "config.json",
        {
            k: lock[k]
            for k in [
                "gold",
                "scorer",
                "upstream",
                "endpoint",
                "judge",
                "max_tokens",
                "temperature",
                "thinking",
                "ids",
            ]
        },
    )
    files = [
        Path(__file__),
        root / "评分约定.md",
        root / "fit01/lock.json",
        base,
        G / "evaluation/config.json",
        G / "evaluation/scores.jsonl",
        BUNDLE / "gold.jsonl",
        BUNDLE / "upstream/compute_ai_tutor_eval_metrics.py",
        out / "plan.jsonl",
        out / "texts.jsonl",
        out / "config.json",
    ]
    info = dict(
        n=len(items),
        pending=len(todo),
        cache=len(cached),
        methods=Counter(k for t in todo for k in t["methods"]),
        hashes={str(f): digest(f) for f in files},
    )
    dump(out / "manifest.json", info)
    print(info["methods"], len(todo))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
