"""Re-use only held predictions from grouped CV for two matched slot interventions."""

from pathlib import Path

from .audit import paired
from .experiment import data, dump, inputs, lines, packet, root, start
from .harness import combine, screen
from .swap import intervene, robust, swapped

source = root / "harness_replication_20261216_r1"


def policy(r, model):
    a = robust(r, model)
    recent = [p["pos"] for p in reversed(r["pool"]) if p["x"][3]]
    return {
        "alternating": a["alternating"],
        "screened": screen(r, combine(a)),
        "hybrid": combine(a),
        "lex_joint": combine(a, ("bm25", "joint", "joint")),
        "lex_tag": combine(a, ("bm25", "knowledge_overlap", "joint")),
        "lex_recent": combine(dict(a, recent=recent), ("bm25", "recent", "recent")),
        "lex_stable": combine(a, ("bm25", "stable", "stable")),
    }


def run(out):
    R, raw = inputs()
    seeds = [42, 314, 2718]
    dump(
        out / "config.json",
        {
            "seeds": seeds,
            "code": data.digest(Path(__file__)),
            "ids": [r["id"] for r in R[:560]],
            "source": data.digest(source / "config.json"),
            "metrics": ["identity", "matched", "same_tags", "all_views"],
        },
    )
    fits = {
        s: [data.read_json(source / f"fit_{s}_{k}.json") for k in range(5)]
        for s in seeds
    }
    panels = {
        s: {x["id"]: x for x in data.read_jsonl(source / f"paired_{s}.jsonl")}
        for s in seeds
    }
    result = []
    for j, (r, p) in enumerate(zip(R[:560], raw[:560], strict=True)):
        c, h = packet.tb.cc.unpack(p)
        changed = {}
        for name, exact in [("matched", False), ("same_tags", True)]:
            new, perm = intervene(c, h, exact)
            assert packet.tb.offline.history_statistics(
                h, c
            ) == packet.tb.offline.history_statistics(new, c)
            changed[name] = (swapped(r, c, h, new, perm), perm)
        for s in seeds:
            peer = panels[s][r["id"]]
            fit = fits[s][peer["fold"]]
            assert j in fit["test"] and j not in fit["fit"]
            m = fit["ranker"]
            actions = {"identity": policy(r, m)}
            assert actions["identity"]["screened"] == peer["ranks"]["hybrid"]
            for name, (z, mapping) in changed.items():
                actions[name] = {
                    k: [mapping[x] for x in v] for k, v in policy(z, m).items()
                }
            result.append(
                {
                    "id": r["id"],
                    "qid": r["qid"],
                    "seed": s,
                    "actions": actions,
                    "changed": {
                        n: sum(i != v for i, v in enumerate(q))
                        for n, (_, q) in changed.items()
                    },
                    "reason": peer["reason"],
                    "content": peer["content"],
                }
            )
    lines(out / "paired.jsonl", result)
    stats = {}
    for head in ["reason", "content"]:
        byseed = {}
        for s in seeds:
            items = [r for r in result if r["seed"] == s and r[head]]
            counts = {}
            for name in items[0]["actions"]["identity"]:
                matrix = [
                    [
                        bool(set(r["actions"][k][name]) & set(r[head]))
                        for k in r["actions"]
                    ]
                    for r in items
                ]
                counts[name] = [sum(a) for a in zip(*matrix, strict=True)] + [
                    sum(all(x) for x in matrix)
                ]
            byseed[s] = counts
            print(head, s, counts, flush=True)
        side = {}
        for challenger in [
            "alternating",
            "lex_tag",
            "lex_joint",
            "lex_recent",
            "lex_stable",
            "hybrid",
        ]:
            items = [r for r in result if r[head]]
            indicators = [
                [
                    int(all(set(v[k]) & set(r[head]) for v in r["actions"].values()))
                    for r in items
                ]
                for k in [challenger, "screened"]
            ]
            side[challenger] = paired(items, *indicators)
        stats[head] = {
            "byseed": byseed,
            "pooled_clustered": side,
            "unique": len(items) // 3,
            "moved": {
                n: sum(r["changed"][n] > 0 for r in items) // 3
                for n in ("matched", "same_tags")
            },
        }
    dump(out / "summary.json", stats)


if __name__ == "__main__":
    start(run)
