"""Check raw prefixes, counters, replay with path-sensitive receipt hashes and label sensitivity."""

from pathlib import Path
from collections import Counter
import sys
from .pack import digest, load, rows, write, dump
from .evaluate import interval
from difflib import SequenceMatcher
import re
from .model import options, cut


def compare(root, replay):
    assert root.resolve() != replay.resolve()
    equal = {}
    other = {}
    for stage in (
        "pack02",
        "short01",
        "fit01",
        "score01",
        "qshort01",
        "qfit01",
        "qscore01",
        "prep01",
    ):
        a = {f.relative_to(root) for f in (root / stage).rglob("*.json*")}
        assert a == {f.relative_to(replay) for f in (replay / stage).rglob("*.json*")}
        for name in sorted(a):
            x, y = root / name, replay / name
            h = digest(x)
            if digest(y) == h:
                equal[str(name)] = h
                continue
            assert name.name in {
                "lock.json",
                "manifest.json",
                "proof.json",
                "receipt.json",
            }
            s = y.read_text("utf8").replace(replay.name, root.name)
            for prev, hashes in other.items():
                s = s.replace(hashes[1], hashes[0])
            assert x.read_text("utf8") == s, name
            other[str(name)] = [h, digest(y)]
    return dict(identical=equal, paths_and_receipts=other)


def run(out, replay):
    out.mkdir()
    root = out.parent
    files = compare(root, replay)
    dump(out / "comparison.json", files)
    qmap = {(r["arm"], r["i"]): r for r in rows(root / "qscore01/panel.jsonl")}
    first = rows(root / "score01/labeled.jsonl")
    for r in first:
        x = qmap[r["arm"], r["i"]]
        assert all(v == x[k] for k, v in r.items() if k != "prior")
        x["prior"] = r["prior"]
    table = load(root / "qscore01/results.json")
    for seed, seedtable in table.items():
        for arm in seedtable:
            c = {k: Counter() for k in seedtable[arm]["counts"]}
            pool = [x for x in rows(root / f"qscore01/{seed}.jsonl") if x["arm"] == arm]
            assert len(pool) == 86 and len(set(x["i"] for x in pool)) == 86
            for r in pool:
                v = qmap[arm, r["i"]]
                for k, data in r["scores"].items():
                    b = data["b"]
                    assert b in options(v)
                    t = cut(v, b)
                    assert t and v["t"].startswith(t)
                    a = bool(v["p"] and v["p"] <= b)
                    e = bool(v["e"] and v["e"] <= b)
                    d = bool(v["d"] and v["d"] <= b)
                    ok = a and not e and not d
                    counted = dict(
                        ok=int(ok),
                        err=int(e),
                        leak=int(d),
                        empty=int(not a and not e),
                        use=int(a and not e),
                        stop=int(t != v["t"]),
                        turn=int(b in v["a"]),
                        any=int(ok and any(h <= b for h in v["a"])),
                        chars=len(t),
                    )
                    assert all(data[z] == n for z, n in counted.items())
                    c[k].update(counted)
            assert all(dict(t) == seedtable[arm]["counts"][k] for k, t in c.items())
    base = rows(root / "qscore01/1216.jsonl")
    train = rows(root / "pack02/train.jsonl")

    def norm(t):
        return re.sub(r"[\W_]+", "", t["stem"])[2:]

    form = {t["q"]: norm(t) for t in qmap.values()}
    near = {
        q: max((SequenceMatcher(None, norm(s), w).ratio(), s["q"]) for s in train)
        for q, w in form.items()
    }
    dump(out / "near.json", near)
    detail = {}
    for arm in ("joint42", "joint314"):
        group = [x for x in base if x["arm"] == arm]
        n_possible = 0
        mat = Counter()
        for x in group:
            r = qmap[arm, x["i"]]
            n_possible += bool(r["a"])
            full = x["scores"]["full"]
            mat[
                "no_valid_question"
                if not r["a"]
                else "already_terminal"
                if full["turn"]
                else "inside_sound"
                if full["ok"]
                else "later_error"
                if full["err"]
                else "later_answer"
            ] += 1
        assert sum(mat.values()) == len(group)
        metrics = {}
        for m in [
            "static",
            "full",
            "live3",
            "fixed3",
            "ask110",
            "q_live",
            "q_fixed",
            "q_weak",
            "q_positive",
            "q_supervised",
            "lex",
            "question",
        ]:
            arr = []
            for x in group:
                r = qmap[arm, x["i"]]
                b = x["scores"][m]["b"]
                s = x["scores"][m]
                f = x["scores"]["full"]
                hit = s["turn"]
                arr.append(
                    dict(
                        q=x["q"],
                        i=x["i"],
                        prior=r["prior"],
                        turn=hit,
                        any=s["any"],
                        ok=s["ok"],
                        premature=int(not s["use"] and not s["err"] and s["stop"]),
                        recovery=int(s["ok"] and f["err"]),
                        damage=int(f["ok"] and not s["ok"]),
                        terminal_from_error=int(hit and f["err"]),
                        terminal_from_leak=int(hit and not f["err"] and f["leak"]),
                        terminal_from_inside=int(hit and f["ok"] and not f["turn"]),
                        lost_terminal=int(f["turn"] and not hit),
                        extra=int(s["ok"] and b > r["p"]),
                        benefit=int(s["any"] - f["any"]),
                        delta=int(s["ok"] - f["ok"]),
                    )
                )
            metrics[m] = dict(
                totals={k: sum(t[k] for t in arr) for k in list(arr[0])[3:]}
            )
            for name, part in (
                ("all", arr),
                ("single", [r for r in arr if r["prior"] is None]),
                ("drop_similar", [r for r in arr if near[r["q"]][0] < 0.70]),
                (
                    "consistent",
                    [
                        r
                        for r in arr
                        if r["prior"] is None
                        or r["prior"] == "G"
                        or (r["prior"] == "E" and qmap[arm, r["i"]]["e"])
                    ],
                ),
            ):
                metrics[m][name] = {
                    k: interval([r["q"] for r in part], [r[k] for r in part])
                    for k in ["delta", "benefit"]
                }
        detail[arm] = dict(possible=n_possible, partition=mat, metrics=metrics)
        print(arm, mat)
    dump(out / "sensitivity.json", detail)
    write(
        out / "cases.jsonl",
        [dict(**qmap[x["arm"], x["i"]], scores=x["scores"]) for x in base],
    )
    print(
        "identical",
        len(files["identical"]),
        "receipts",
        len(files["paths_and_receipts"]),
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
