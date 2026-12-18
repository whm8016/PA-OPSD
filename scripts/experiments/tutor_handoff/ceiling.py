"""Decompose whether a fix exists, is selected and keeps Content. No fitting."""

from pathlib import Path
import sys, collections
import numpy as np
from .pack import rows, load, write, dump, digest
from .learn import SEEDS
from .evaluate import interval
from .prepare import METHODS

KEYS = ["ok", "err", "empty", "turn", "any", "leak", "stop"]


def audit_math(out, root):
    for f, h in load(root / "accept01/lock.json").items():
        assert digest(Path(f)) == h
    allresults = {}
    for seed in SEEDS:
        choices = {
            (x["i"], x["arm"]): x["choices"]
            for x in rows(root / f"accept01/{seed}.jsonl")
        }
        data = rows(root / f"qscore01/{seed}.jsonl")
        evidence = []
        table = {}
        for arm in ["joint42", "joint314"]:
            group = [r for r in data if r["arm"] == arm]
            qs = [x["q"] for x in group]
            result = {}
            methods = list(choices[group[0]["i"], arm])
            by = {m: [] for m in METHODS + methods}
            for x in group:
                pick = choices[x["i"], arm]
                selections = {**{m: m for m in METHODS}, **pick}
                for m, k in selections.items():
                    by[m].append(x["scores"][k])
                evidence.append(
                    dict(
                        i=x["i"],
                        arm=arm,
                        q=x["q"],
                        picks=selections,
                        scores={m: x["scores"][m] for m in METHODS},
                    )
                )
            for m, s in by.items():
                p = m.split("_")[0]
                z = {a: sum(t[a] for t in s) for a in KEYS}
                z["won"] = sum(t["ok"] > f["ok"] for t, f in zip(s, by["full"]))
                z["lost"] = sum(t["ok"] < f["ok"] for t, f in zip(s, by["full"]))
                frac = z["stop"] / max(1, sum(a["stop"] for a in by[p]))
                z["matched_rate"] = frac
                z["random_expectation"] = sum(
                    (a["ok"] * frac + f["ok"] * (1 - frac))
                    for a, f in zip(by[p], by["full"])
                )
                z["vs_full"] = interval(
                    qs, [a["ok"] - f["ok"] for a, f in zip(s, by["full"])]
                )
                result[m] = z
            table[arm] = result
        write(out / f"{seed}.jsonl", evidence)
        allresults[seed] = table
    dump(out / "math.json", allresults)


def joint(out, root, source):
    graded = rows(source / "paired.jsonl")
    texts = {t["hash"]: t for t in rows(source / "audited.jsonl")}
    sub = [x for x in rows(out / "1216.jsonl") if x["arm"] == "joint42"]
    assert len(sub) == 86
    raw = []
    stats = collections.defaultdict(list)
    for x in sub:
        g = graded[x["i"] - 1]
        assert g["i"] == x["i"] and g["q"] == x["q"] and not g["image"]
        y = x["scores"]
        c = g["scores"]
        for m, t in y.items():
            assert t["chars"] == len(texts[g["actions"][m]]["content"])
        z = dict(i=x["i"], q=x["q"], ok=y["full"]["ok"], error=y["full"]["err"], cut={})
        for method, m in x["picks"].items():
            delta = y[m]["ok"] - y["full"]["ok"]
            change = g["actions"][m] != g["actions"]["full"]
            dc = (
                0
                if not change
                else None
                if c[m] is None or c["full"] is None
                else c[m] - c["full"]
            )
            z["cut"][method] = dict(action=m, change=change, dc=dc, delta=delta)
            stats[method].append(z["cut"][method])
        raw.append(z)
    write(out / "cases.jsonl", raw)
    qs = [z["q"] for z in raw]
    table = {}
    for m, obs in stats.items():
        preserve = sum(
            x["dc"] is not None and x["dc"] >= 0 and x["delta"] > 0 for x in obs
        )
        unk = sum(x["dc"] is None and x["delta"] > 0 for x in obs)
        r = dict(
            changed=sum(x["change"] for x in obs),
            gain=sum(x["delta"] > 0 for x in obs),
            lost=sum(x["delta"] < 0 for x in obs),
            joint=[preserve, preserve + unk],
        )
        r["strata"] = {}
        for name, pred in [
            ("gain", lambda x: x["delta"] > 0),
            ("lost", lambda x: x["delta"] < 0),
            ("same_changed", lambda x: x["delta"] == 0 and x["change"]),
            ("error_erased", lambda x: x["error"] and not x["now"]["err"]),
            ("error_remains", lambda x: x["error"] and x["now"]["err"]),
            ("ok_kept", lambda x: x["ok"] and x["now"]["ok"]),
            ("all", lambda x: True),
        ]:
            group = [
                j
                for j, (x, z) in enumerate(zip(obs, raw))
                if pred(
                    dict(
                        **x,
                        error=z["error"],
                        ok=z["ok"],
                        now=sub[j]["scores"][x["action"]],
                    )
                )
            ]
            indices = [j for j in group if obs[j]["dc"] is not None]
            dv = [obs[j]["dc"] for j in indices]
            r["strata"][name] = dict(
                n=len(group),
                count=len(indices),
                above=sum(d > 0 for d in dv),
                below=sum(d < 0 for d in dv),
                paired=interval([qs[j] for j in indices], dv) if dv else None,
            )
        rate = r["changed"] / max(1, sum(o["change"] for o in stats[m.split("_")[0]]))
        original = [o["dc"] for o in stats[m.split("_")[0]]]
        r["expected_random_dc"] = (
            rate * sum(original) / 86 if None not in original else None
        )
        table[m] = r
    won = [
        [z["cut"][m]["dc"] for m in METHODS if z["cut"][m]["delta"] > 0] for z in raw
    ]
    ceiling = dict(
        failed=sum(1 - x["ok"] for x in raw),
        reachable=sum(bool(a) for a in won),
        joint=[
            sum(
                any((d is None and unknown) or (d is not None and d >= 0) for d in a)
                for a in won
            )
            for unknown in (False, True)
        ],
    )
    dump(out / "decomposition.json", dict(oracle=ceiling, methods=table))
    print(ceiling)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir()
    audit_math(out, out.parent)
    if len(sys.argv) > 2:
        joint(out, out.parent, Path(sys.argv[2]))
