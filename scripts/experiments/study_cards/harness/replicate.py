"""Repeat grouped fits and the timing intervention within the original training pool."""

from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .audit import macro, paired
from .experiment import data, dump, inputs, lines, packet, start
from .features import fields
from .harness import combine, screen
from .learn import fit_choice, targets
from .paired_fit import design, features, fit_pair, readout, router
from .swap import robust


def arrays(cases):
    return tuple(np.array(a) for a in zip(*cases, strict=True))


def run(out):
    R, raw = inputs()
    R, raw = R[:560], raw[:560]
    labels = [data.assistant_target(r) for r in raw]
    y = np.array([r["diagnosis"] for r in labels])
    ids = [r["id"] for r in R]
    items = np.array([r["qid"] for r in R])
    groups = np.empty(len(R), int)
    for i, part in enumerate(
        packet.tb.components(
            [dict(data.group_metadata(r), index=j) for j, r in enumerate(raw)]
        )
    ):
        for o in part:
            groups[o["index"]] = i
    seeds = [42, 314, 2718]
    dump(
        out / "config.json",
        {
            "ids": ids,
            "groups": groups.tolist(),
            "seeds": seeds,
            "code": data.digest(Path(__file__)),
            "fixed": ["420 base formula", "3 slot hybrid", "screen .10"],
            "judge": 0,
        },
    )
    pub = [{"sample_id": p["sample_id"], "messages": p["messages"][:2]} for p in raw]
    X = arrays([design(r, p) for r, p in zip(R, pub, strict=True)])
    strict = []
    for r, p in zip(R, pub, strict=True):
        cur, hist = packet.tb.cc.unpack(p)
        h0 = [s for s in hist if fields(s)["date"] < fields(cur)["date"]]
        msg = p["messages"][1]
        msg0 = dict(
            msg, content=msg["content"].replace("\n\n".join(hist), "\n\n".join(h0))
        )
        p0 = dict(p, messages=[p["messages"][0], msg0])
        stat = list(packet.tb.offline.history_statistics(h0, cur).values())
        strict.append(design(dict(r, hist=stat), p0))
    V = arrays(strict)
    assert (X[0] == V[0]).all()
    allx = tuple(np.concatenate([x, v]) for x, v in zip(X, V, strict=True))
    # Old router inputs: same character text, 10 features, median imputation.
    original = np.array(
        [
            [s, *[np.nan if v is None else v for v in r["hist"]]]
            for s, r in zip(X[0], R, strict=True)
        ],
        dtype=object,
    )
    reports = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        rows = []
        for j, (fit, test) in enumerate(cv.split(groups, y, groups)):
            assert not any(
                data.overlaps([raw[i] for i in fit], [raw[i] for i in test]).values()
            )
            ranker = {
                task: fit_choice([R[i] for i in fit], [labels[i] for i in fit], task)
                for task in ["reason", "content"]
            }
            dump(
                out / f"fit_{seed}_{j}.json",
                {"fit": fit.tolist(), "test": test.tolist(), "ranker": ranker},
            )
            tree = router.fit_tree(X[2][fit][:, [0, 1, 6, 3, 4, 5]], y[fit], 2, 16)
            previous = router.qp.fit(original, y, fit, 0, 0)
            old = readout(tree, X[2][test], previous.predict(original[test]))
            mats, _ = features(allx, fit)
            clf, _ = fit_pair(mats[0], y, items, fit, 0)
            candidate = readout(tree, X[2][test], clf.predict(mats[0][test]))
            cut = readout(tree, V[2][test], clf.predict(mats[0][test + 560]))
            accepted = np.where(candidate == cut, candidate, old)
            for ix, a, b, c, d in zip(test, old, candidate, cut, accepted, strict=True):
                r = R[ix]
                ranks = robust(r, ranker)
                recent = [h["pos"] for h in reversed(r["pool"]) if h["x"][3]]
                options = {
                    "alt": r["base"]["alternating"],
                    "hybrid": screen(r, combine(ranks)),
                    "lex_recent": combine(
                        dict(ranks, recent=recent), ["bm25", "recent", "recent"]
                    ),
                    "lex_tag": combine(ranks, ["bm25", "knowledge_overlap", "joint"]),
                    "lex_joint": combine(ranks, ["bm25", "joint", "joint"]),
                }
                rows.append(
                    dict(
                        id=r["id"],
                        qid=r["qid"],
                        fold=j,
                        gold=y[ix],
                        old=a,
                        prefix=b,
                        strict=c,
                        released=d,
                        ranks=options,
                        **{
                            head: targets(r, labels[ix][head])
                            for head in ("reason", "content")
                        },
                    )
                )
        assert len(rows) == len({r["id"] for r in rows}) == 560
        lines(out / f"paired_{seed}.jsonl", rows)
        s = {
            k: macro(rows, [r[k] for r in rows])
            for k in ["old", "prefix", "strict", "released"]
        }
        print(
            seed,
            [(k, s[k]["correct"], round(s[k]["macro_f1"], 4)) for k in s],
            flush=True,
        )
        for head in ["reason", "content"]:
            valid = [r for r in rows if r[head]]
            hits = {
                m: [bool(set(r["ranks"][m]) & set(r[head])) for r in valid]
                for m in valid[0]["ranks"]
            }
            s[head] = {m: paired(valid, h, hits["hybrid"]) for m, h in hits.items()}
            print(head, len(valid), {m: sum(h) for m, h in hits.items()}, flush=True)
        reports.append(s)
    dump(out / "summary.json", reports)


if __name__ == "__main__":
    start(run)
