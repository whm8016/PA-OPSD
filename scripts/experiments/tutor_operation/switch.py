"""Offline two-draft policies. No score or reason fields are used in choosing."""

from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import sys
from .extract import PACK, EXTERNAL, stem, load, read, write, dump, sha, ops
from .review import METHODS
from .features import risk
from .roles import classify
from ..tutor_peer.policy import NAMES


def flags(s, t, cards, models):
    if any(x in s for x in ["image_", "如图", "下图"]):
        return {}
    d = classify(cards, s, t)
    for k in ("fixed3", "live3"):
        d[k] = [m["key"] for m in ops(t) if risk(models[k], m["key"], s) >= 0.5]
    return {k: v for k, v in d.items() if v}


def choose(a, b, m):
    if m == "keep":
        return False
    if m == "replace":
        return True
    return bool(a.get(m)) and not bool(b.get(m))


def bounds(a, b, swap):
    if not swap:
        return (0.0, 0.0)
    return (
        (1 if b is None else b) - (5 if a is None else a),
        (5 if b is None else b) - (1 if a is None else a),
    )


def old_stats(rows):
    n = len(rows)
    return dict(
        n=n,
        swaps=sum(x["swap"] for x in rows),
        people=len({x["i"] for x in rows if x["swap"]}),
        missing=sum(x["grade"] is None for x in rows),
        avg=[
            sum(x["grade"] if x["grade"] is not None else z for x in rows) / n
            for z in (1, 5)
        ],
        delta=[sum(x["delta"][i] for x in rows) / n for i in (0, 1)],
        transitions=Counter(
            x["transition"] for x in rows if x["transition"] and x["swap"]
        ),
    )


def stats(rows):
    n = len(rows)
    c = Counter(v["old"] + v["new"] for v in rows if v["swap"])
    return dict(
        n=n,
        swaps=sum(c.values()),
        before=Counter(v["old"] for v in rows),
        after=Counter(v["new"] for v in rows),
        transitions=c,
        net=(c["EG"] - c["GE"]) / n,
        people=len({v["i"] for v in rows if v["swap"]}),
    )


def run(out):
    out.mkdir()
    root = out.parent
    for stage in ("review01", "induce01", "fit01"):
        for f, h in load(root / stage / "lock.json").items():
            assert sha(Path(f)) == h
    cards = load(root / "induce01/rules.json")
    models = load(root / "fit01/1216/weights.json")
    panel = read(root / "review01/graded.jsonl")
    blocks = defaultdict(list)
    for r in panel:
        r["alarm"] = flags(r["stem"], r["t"], cards, models)
        assert all(r["alarm"].get(k, []) == r["found"].get(k, []) for k in METHODS)
        blocks[r["i"]].append(r)
    assert len(blocks) == 13 and all(len(g) == 15 for g in blocks.values())
    pub = read(PACK / "public.jsonl")
    old = read(root / "eval01/main.jsonl")
    raw = read(EXTERNAL / "main.jsonl")
    for a in old:
        j, i = a["j"], a["i"] - 1
        assert raw[i]["text"][j] == a["text"] and raw[i]["id"] == pub[i]["id"]
        g = raw[i]["scores"][j]
        assert (g[4] if g else None) == a["grade"]
        a["f"] = flags(stem(pub[i]), a["text"], cards, models)
        assert bool(a["f"].get("live3")) == a["alarm"]
    table = {}
    for m in ["keep", "replace", "live3", "fixed3", *METHODS]:
        older = []
        for i in range(140):
            a, *others = old[i * 6 : i * 6 + 6]
            assert a["j"] == 0 and all(v["i"] == a["i"] == i + 1 for v in others)
            for b in others:
                swap = choose(a["f"], b["f"], m)
                v = b if swap else a
                trans = a["archived"] + ">" + v["archived"] if a["archived"] else None
                older.append(
                    dict(
                        i=i + 1,
                        q=a["q"],
                        j=b["j"],
                        second=NAMES[b["j"]],
                        swap=swap,
                        grade=v["grade"],
                        delta=bounds(a["grade"], b["grade"], swap),
                        transition=trans,
                    )
                )
        pairs = []
        for i, g in blocks.items():
            for a, b in permutations(g, 2):
                swap = choose(a["alarm"], b["alarm"], m)
                pairs.append(
                    dict(
                        i=i + 1,
                        q=a["q"],
                        a=a["code"],
                        b=b["code"],
                        swap=swap,
                        old=a["label"],
                        new=(b if swap else a)["label"],
                    )
                )
        dest = out / m
        dest.mkdir()
        write(dest / "old.jsonl", older)
        write(dest / "pair.jsonl", pairs)
        per = {
            q: stats([r for r in pairs if r["q"] == q])
            for q in sorted({r["q"] for r in pairs})
        }
        table[m] = dict(
            old=old_stats(older),
            second={
                n: old_stats([r for r in older if r["second"] == n]) for n in NAMES[1:]
            },
            pair=stats(pairs),
            by_q=per,
            macro_net=sum(t["net"] for t in per.values()) / len(per),
        )
        print(m, table[m]["old"]["delta"], table[m]["pair"]["transitions"])
    dump(out / "summary.json", table)
    dump(
        out / "receipt.json",
        {
            str(f): sha(f)
            for f in [
                root / "换稿约定.md",
                Path(__file__),
                EXTERNAL / "main.jsonl",
                out / "summary.json",
            ]
        },
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
