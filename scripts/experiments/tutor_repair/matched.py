"""Same current question, same old question, opposite real outcomes. No message edits."""

import itertools, sys
from collections import Counter, defaultdict
from .task import *
from .measure import within_question
import numpy as np


def pair_audit(data):
    # Directed pair is always a success followed by another learner's failure.
    # Unit of macro reporting is the current question, not the reused students.
    cells = []
    for u, v in itertools.permutations(data, 2):
        if u["q"] != v["q"]:
            continue
        for h in sorted(set(u["good"]) & set(v["bad"])):
            assert u["id"] != v["id"]

            def hit(x, k):
                return int(h in x[k]) if k != "first" else int(h == x[k])

            cells.append(
                dict(
                    q=u["q"],
                    old=h,
                    win=u["i"],
                    loss=v["i"],
                    wu=u["id"],
                    lu=v["id"],
                    success=hit(u, "first"),
                    failure=hit(v, "first"),
                    full_success=hit(u, "refs"),
                    full_failure=hit(v, "refs"),
                    front_success=int(u["front"] == h),
                    front_failure=int(v["front"] == h),
                    cite_u=u["text"][:130],
                    cite_v=v["text"][:130],
                )
            )

    def agg(side):
        g = defaultdict(list)
        for t in cells:
            g[t["q"]].append(t[side + "success"] - t[side + "failure"])
        return dict(
            plus=sum(t[side + "success"] for t in cells),
            minus=sum(t[side + "failure"] for t in cells),
            equal_both=sum(t[side + "success"] * t[side + "failure"] for t in cells),
            macro=float(np.mean([np.mean(x) for x in g.values()])),
        )

    return dict(
        triples=len(cells),
        pairs=len(set(tuple(sorted((t["win"], t["loss"]))) for t in cells)),
        students=len(set(y for t in cells for y in [t["win"], t["loss"]])),
        q=len(set(t["q"] for t in cells)),
        first=agg(""),
        full=agg("full_"),
        front=agg("front_"),
    ), cells


def item(r, z, j):
    now, g, b = facts(r)
    hist = split(r)[1][H]
    assert r["id"] == z["id"]
    return dict(
        q=now,
        id=r["id"],
        i=j + 1,
        bad=sorted(b),
        text=z["content"],
        front=q(hist[0]) if hist else None,
        **status(r, z["content"]),
    )


def run(o, out, mode):
    out.mkdir()
    d = rows(o / "panel02/dev.jsonl")
    p = o.parent / "harness_cross_20261216_r1"
    results = {}

    def save(tag, u):
        r, c = pair_audit(u)
        results[tag] = r
        for x in c:
            add(out / (tag + ".jsonl"), x)

    if mode == "archive":
        old = o.parent / "grounded_opd_bupt_20261215_r1"
        t = rows(old / "panel01/train.jsonl")
        y = rows(old / "uniform/rollouts.jsonl")
        save(
            "source",
            [
                item(a, dict(id=b["id"], content=b["response"]), j)
                for j, (a, b) in enumerate(zip(t, y, strict=True))
            ],
        )
        students = rows(p / "extra01/paired.jsonl")
        panels = rows(p / "panel.jsonl") + rows(p / "extra.jsonl")
        for v in "ABRE":
            rec = [x for x in panels if x["arm"] == v]
            assert len(rec) == 140
            save(
                "original_" + v,
                [
                    item(x, dict(id=y["id"], content=y[v]["text"]), j)
                    for j, (x, y) in enumerate(zip(rec, students, strict=True))
                ],
            )
        strengths = {}
        for v in "ABRE":
            rec = [x for x in panels if x["arm"] == v]
            ctr = Counter()
            for x, y in zip(rec, students, strict=True):
                hist = split(x)[1][H]
                now, g, b = facts(x)
                m = status(x, y[v]["text"])
                refs = set(y["refs"])
                first = next((q(i) for i in hist), None)
                valid = next((q(i) for i in hist if q(i) in g), None)
                for name, value in [
                    ("front", first),
                    ("first_known_success", valid),
                    ("model", m["first"]),
                ]:
                    ctr[name + "__success"] += int(value in g)
                    ctr[name + "__reference"] += int(value in refs)
                    ctr[name + "__both"] += int(value in refs & g)
                ctr["ref_reachable"] += int(bool(refs & (g | b)))
                ctr["eligible"] += int(bool(g))
                ctr["any_support"] += int(m["safe"])
            strengths[v] = dict(ctr)
        write(out / "strong.json", strengths)
    elif mode == "trained":
        for arm in ["start", "live", "fixed", "random", "rule"]:
            for v in ["A", "T", "B"]:
                y = rows(o / "read01/result" / f"{arm}_{v}.jsonl")
                save(
                    arm + "_" + v,
                    [
                        item(a[v], b, j)
                        for j, (a, b) in enumerate(zip(d, y, strict=True))
                    ],
                )
    else:
        raise ValueError(mode)
    write(out / "summary.json", results)
    for k, r in results.items():
        print(k, r["pairs"], r["triples"], r["q"], r["first"])


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
