"""Post hoc. Compare two full original replies; no calls. Preserve missingness."""

from pathlib import Path
from collections import Counter
import sys
from .pack import S, digest, load, rows, dump, write
from .learn import SEEDS
from .model import make
from .content import avg, diff
from .evaluate import interval


def gap(x, m):
    values = [sum(m["w"].get(k, 0.0) * a for k, a in f.items()) for f in x["F"]]
    return max(values) - values[-1]


def run(out, grade, upper):
    out.mkdir()
    root = out.parent
    cfg = load(S / "evaluation/config.json")
    assert all(cfg[k] == v for k, v in load(root / "prep01/config.json").items())
    assert digest(S / "generate/responses.jsonl") == cfg["sha256"]["joint314"]
    for d in ("fit01", "pack02"):
        for f, h in load(root / d / "lock.json").items():
            assert digest(Path(f)) == h
    zs = {
        r["id"]: avg(r["content_scores"])
        for r in rows(S / "evaluation/scores.jsonl")
        if r["arm"] == "joint314"
    }
    assert len(zs) == 138
    alt = rows(S / "generate/responses.jsonl")
    base = rows(grade / "paired.jsonl")
    other = {z["i"]: z for z in rows(upper / "cases.jsonl")}
    original = rows(root / "pack02/all.jsonl")
    dev = {(x["i"], x["arm"]): x for x in original}
    math = {
        (x["i"], x["arm"]): x["scores"]["full"]["ok"]
        for x in rows(root / "verify02/cases.jsonl")
    }
    groups = []
    tr = []
    methods = ["live3", "fixed3", "length3", "random3", "shuffle3"]
    for j, (z, s) in enumerate(zip(base, alt, strict=True), 1):
        assert j == z["i"] and cfg["ids"][j - 1] == s["id"]
        x, y = [dev[j, a] for a in ("joint42", "joint314")]
        assert x["q"] == y["q"] == z["q"] and y["t"] == s["content"]
        if z["image"]:
            continue
        c = [z["scores"]["full"], zs.get(s["id"])]
        assert c[0] is not None
        if x["t"] == y["t"]:
            c[1] = c[0]
        ok = [math[j, a] for a in ("joint42", "joint314")]
        cut = any(o["delta"] == 1 and o["dc"] >= 0 for o in other[j]["cut"].values())
        groups.append(
            dict(
                i=j,
                q=z["q"],
                scores=c,
                ok=ok,
                cut=cut,
                chars=[len(x["t"]), len(y["t"])],
                same=x["t"] == y["t"],
            )
        )
        tr.append(
            {mode: [make(r, mode) for r in (x, y)] for mode in ("full", "length")}
        )
    assert len(groups) == 86
    write(out / "groups.jsonl", groups)
    counts = Counter()
    for r in groups:
        a, b = r["scores"]
        if r["cut"]:
            counts["cut"] += 1
        if r["ok"] == [0, 1]:
            counts["mathematical"] += 1
            if b is None:
                counts["unknown"] += 1
            elif b >= a:
                counts["both"] += 1
                if r["cut"]:
                    counts["overlap"] += 1
            else:
                counts["down"] += 1
    table = {}
    for seed in SEEDS:
        models = load(root / f"fit01/{seed}/models.json")
        decisions = []
        for x, r in zip(tr, groups):
            a, b = r["chars"]
            choices = dict(
                original=0, alternate=1, longer=int(b > a), shorter=int(b < a)
            )
            gaps = {}
            for m in methods:
                u, w = [
                    gap(d, models[m]) for d in x["length" if m == "length3" else "full"]
                ]
                choices[m] = int(w < u)
                gaps[m] = [u, w]
            decisions.append(dict(i=r["i"], q=r["q"], choice=choices, gaps=gaps))
        write(out / f"{seed}.jsonl", decisions)
        qs = [x["q"] for x in groups]
        table[seed] = {}
        for k in decisions[0]["choice"]:
            select = [t["choice"][k] for t in decisions]
            dc = diff(
                [p if not x["same"] else 0 for p, x in zip(select, groups)],
                [0] * len(groups),
                qs,
                [r["scores"][p] for p, r in zip(select, groups)],
                [r["scores"][0] for r in groups],
            )
            delta = [r["ok"][p] - r["ok"][0] for p, r in zip(select, groups)]
            table[seed][k] = dict(
                change=dc,
                math=interval(qs, delta),
                saved=delta.count(1),
                lost=delta.count(-1),
                ok=sum(r["ok"][p] for r, p in zip(groups, select)),
            )
    dump(out / "results.json", dict(ceiling=counts, models=table))
    print(counts)
    for m, r in table[1216].items():
        print(m, r["ok"], r["change"]["bounds"])
    dump(
        out / "inputs.json",
        {
            str(f): digest(f)
            for f in [
                Path(__file__),
                root / "整稿复核约定.md",
                S / "evaluation/scores.jsonl",
                S / "evaluation/config.json",
                grade / "paired.jsonl",
                upper / "cases.jsonl",
            ]
        },
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
