"""Paired, label-blind evidence scoring; only after generation join the locked development references."""

import sys, itertools
from collections import Counter
import numpy as np
from .task import *


def interval(col, classes):
    x = np.asarray(col, dtype=float)
    _, cid = np.unique(classes, return_inverse=True)
    n = int(cid.max() + 1)
    counts = np.bincount(cid)
    val = np.bincount(cid, weights=x)
    rnd = np.random.default_rng(1216)
    idx = rnd.integers(n, size=(10000, n))
    boot = val[idx].sum(1) / counts[idx].sum(1)
    flips = rnd.integers(0, 2, size=(30000, n), dtype=np.int8) * 2 - 1
    prob = (1 + int((abs((flips * val).sum(1)) >= abs(x.sum())).sum())) / 30001
    return dict(
        n=len(x),
        groups=n,
        win=int((x > 0).sum()),
        loss=int((x < 0).sum()),
        pp=100 * x.mean(),
        ci95=np.percentile(100 * boot, [2.5, 97.5]).tolist(),
        ci9875=np.percentile(100 * boot, [0.625, 99.375]).tolist(),
        p=prob,
    )


def metrics(case, z, refs):
    c, g, w = facts(case)
    s = status(case, z["content"])
    s.update(
        text=z["content"],
        cap=len(z["tokens"]) >= 192,
        empty=not z["content"].strip(),
        refhit=bool(set(s["refs"]) & set(refs) & (g | w)),
        refgood=bool(set(s["refs"]) & set(refs) & g),
        firstref=s["first"] in refs and s["first"] in g | w,
        n=len(z["tokens"]),
        positive_front=bool(split(case)[1][H] and q(split(case)[1][H][0]) in g),
        historical_wrong=sorted(w),
        ambiguous=sorted({q(t) for t in split(case)[1][H]} - g - w - {c}),
    )
    return s


def summarize(xs):
    ans = {}
    for v in "ATB":
        ans[v] = {
            k: sum(i[v][k] for i in xs)
            for k in [
                "hit",
                "safe",
                "outside",
                "wrong",
                "silent",
                "refhit",
                "refgood",
                "firstref",
                "cap",
                "empty",
                "n",
                "eligible",
                "positive_front",
            ]
        }
    ans.update(
        {
            k: sum(i[k] for i in xs)
            for k in [
                "both",
                "same",
                "all",
                "anywrong",
                "anyoutside",
                "decline",
                "same_ref",
            ]
        }
    )
    ans["n"] = len(xs)
    return ans


def group_scores(data):
    ids = [i for i, x in enumerate(data) if x["A"]["eligible"]]
    pure = [i for i in ids if data[i]["strict"]]
    ix = {
        k: [j for j in ids if data[j][k]]
        for k in ["changed", "newids", "mixed", "badfirst"]
    }
    return {
        key: summarize([data[i] for i in sel])
        for key, sel in dict(
            whole=range(len(data)),
            primary=ids,
            strict=pure,
            not_eligible=sorted(set(range(len(data))) - set(ids)),
            **ix,
        ).items()
    }


def within_question(xs):
    groups = {}
    for i, j in itertools.combinations(range(len(xs)), 2):
        a, b = xs[i], xs[j]
        if a["q"] != b["q"]:
            continue
        g, h = (set(t["A"]["good"]) for t in (a, b))
        if g and h and not g & h:
            groups.setdefault(a["q"], []).append(
                (
                    a["both"] and b["both"],
                    a["A"]["hit"] and b["A"]["hit"],
                    a["T"]["hit"] and b["T"]["hit"],
                )
            )
    cases = [p for l in groups.values() for p in l]
    return dict(
        n=len(cases),
        nq=len(groups),
        correct=np.sum(cases, axis=0).tolist(),
        by_question_mean=np.mean(
            [np.mean(s, axis=0) for s in groups.values()], axis=0
        ).tolist(),
    )


def compare(data, arm, base, metric=None, view=None, sub="eligible"):
    def val(z):
        return int(z[view][metric] if view else z[metric])

    selected = [
        j
        for j, x in enumerate(data[arm])
        if (
            x["A"]["eligible"]
            if sub == "eligible"
            else bool(x["refs"])
            if sub == "refs"
            else x["strict"] and x["A"]["eligible"]
            if sub == "strict"
            else True
        )
    ]
    return interval(
        [val(data[arm][j]) - val(data[base][j]) for j in selected],
        [data[arm][j]["q"] for j in selected],
    )


def read_data(o, root, arm):
    dev = rows(o / "panel02/dev.jsonl")
    meta = read(o / "panel02/meta.json")
    known = {
        q(t)
        for i in range(1, 4)
        for pair in rows(o / f"panel02/learn{i}.jsonl")
        for t in split(pair[0])[1][H]
    }
    prior = rows(o.parent / "harness_cross_20261216_r1/extra01/paired.jsonl")
    gen = {k: rows(root / f"{arm}_{k}.jsonl") for k in "ATB"}
    cohort = []
    for j, (x, a) in enumerate(zip(dev, prior, strict=True)):
        uid = a["id"]
        current, g, b = facts(x["A"])
        assert current == a["qid"]
        assert bool(a["strict"]) == (not meta[uid]["ties"])
        assert all(x[k]["id"] == gen[k][j]["id"] == uid for k in gen)
        r = {k: metrics(x[k], gen[k][j], a["refs"]) for k in gen}
        u, v = r["A"], r["T"]
        both = u["hit"] and v["hit"]
        r.update(
            i=j + 1,
            id=uid,
            q=current,
            refs=a["refs"],
            strict=a["strict"],
            changed=x["A"] != x["T"],
            mixed=bool(g and b),
            newids=bool(g) and not bool(g & known),
            badfirst=bool(g and b and not v["positive_front"]),
            both=both,
            same=both and u["first"] == v["first"],
            all=u["safe"] and v["safe"],
            anywrong=u["wrong"] or v["wrong"],
            anyoutside=u["outside"] or v["outside"],
            decline=u["silent"] and v["silent"],
            same_ref=u["refhit"] and v["refhit"],
        )
        cohort.append(r)
    return cohort


def report(o, out):
    assert read(o / "read01/verified.json")["ok"]
    out.mkdir()
    root = o / "read01/result"
    data = {
        a: read_data(o, root, a) for a in ("start", "live", "fixed", "random", "rule")
    }
    for j in range(140):
        add(out / "cases.jsonl", {k: v[j] for k, v in data.items()})
    estimates = {k: group_scores(v) for k, v in data.items()}
    write(out / "summary.json", estimates)
    write(out / "students.json", {k: within_question(v) for k, v in data.items()})
    compare_to = {a: compare(data, "live", a, "both") for a in data if a != "live"}
    write(out / "comparison.json", compare_to)
    aux = {}
    for a in data:
        if a == "start":
            continue
        aux[a] = {"strict": compare(data, a, "start", "both", sub="strict")}
        for v in "ATB":
            aux[a][v] = {
                k: compare(
                    data,
                    a,
                    "start",
                    k,
                    v,
                    sub="refs" if k in ["refhit", "refgood"] else "all",
                )
                for k in ["hit", "safe", "wrong", "outside", "refhit", "refgood"]
            }
    write(out / "auxiliary.json", aux)
    print("arm eligible both same all A/T/B first hit, A/T/B reference hit")
    for a, s in estimates.items():
        print(
            a,
            s["primary"]["n"],
            *[s["whole"][k] for k in ("both", "same", "all")],
            *[s["whole"][v][k] for k in ["hit", "refhit"] for v in "ATB"],
        )
    print(compare_to)


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
