"""Grade frozen operation risks. Keep ties, missing cases and independent whole-reply checks."""

from pathlib import Path
from collections import defaultdict, Counter
from itertools import product
import sys
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from .train import labels, SEEDS, LAB
from .extract import load, dump, read, write, sha, EXTERNAL


def rr(values):
    return float(np.mean(values))


def boot(values):
    x = np.array(values, dtype=float)
    gen = np.random.default_rng(1216)
    return dict(
        n=len(x),
        mean=rr(x),
        ci=np.quantile(
            x[gen.integers(len(x), size=(10000, len(x)))].mean(1), [0.025, 0.975]
        ).tolist(),
    )


def score(rows, k):
    items = defaultdict(lambda: [[], []])
    truth = []
    p = []
    for r in rows:
        if r["label"] == 2:
            continue
        v = r["p"][k]
        items[r["q"]][r["label"]].append(v)
        truth.append(r["label"])
        p.append(v)
    h = Counter((i, int(s >= 0.5)) for i, s in zip(truth, p, strict=True))
    by = {
        q: rr(
            [0.5 if abs(a - b) < 1e-10 else float(a > b) for a, b in product(bad, good)]
        )
        for q, (good, bad) in items.items()
        if good and bad
    }
    y = np.asarray(truth)
    return dict(
        by=by,
        overall=boot(list(by.values())),
        auc=float(roc_auc_score(y, p)),
        ap=float(average_precision_score(y, p)),
        tn=h[0, 0],
        fp=h[0, 1],
        tp=h[1, 1],
        fn=h[1, 0],
    )


def contrast(a, b):
    assert a.keys() == b.keys()
    return boot([a[k] - b[k] for k in a])


def operations(root, tag):
    groups = read(root / "raw02" / (tag + ".jsonl"))
    freq = Counter((r["i"], m) for r in groups for m in {c["key"] for c in r["marks"]})
    return groups, freq


def compare(data):
    table = {k: score(data, k) for k in data[0]["p"]}
    main = table["live3"]["by"]
    paired = {k: contrast(main, v["by"]) for k, v in table.items() if k != "live3"}
    return dict(arms=table, delta=paired)


def human(root, out, data):
    lookup = {(x["q"], x["key"]): x for x in data}
    refs = read(root.parent / "math_content_20261216_r1/panel01/responses.jsonl")
    math = {(x["id"], x["text"]): x["flag"] for x in refs}
    stats = {}
    for tag in ["main", "six", "four"]:
        external = read(EXTERNAL / (tag + ".jsonl"))
        allrows, freq = operations(root, tag)
        combined = []
        for r in allrows:
            e = external[r["i"]]
            j = r["slot"]
            assert r["q"] == e["q"] and r["text"] == e["text"][j]
            keys = sorted({m["key"] for m in r["marks"]})
            ops = [lookup[(r["q"], m)] for m in keys]
            bad = any(t["label"] == 1 for t in ops)
            good = any(t["label"] == 0 for t in ops)
            alarm = any(t["p"]["live3"] >= 0.5 for t in ops)
            gt = math.get((e["id"], r["text"])) if tag == "main" else None
            combined.append(
                dict(
                    i=r["i"] + 1,
                    q=r["q"],
                    j=j,
                    text=r["text"],
                    keys=keys,
                    alarm=alarm,
                    bad=bad,
                    good=good,
                    archived=gt,
                    grade=e["scores"][j][4] if e["scores"][j] else None,
                )
            )
        write(out / (tag + ".jsonl"), combined)
        by = {}
        for key, part in [
            ("all", combined),
            ("prior", [r for r in combined if r["archived"] is not None]),
        ]:
            if not part:
                continue
            by[key] = dict(
                n=len(part),
                with_op=sum(bool(r["keys"]) for r in part),
                bad=sum(r["bad"] for r in part),
                alarm=sum(r["alarm"] for r in part),
                overlap=sum(r["alarm"] and r["bad"] for r in part),
                students=len({r["i"] for r in part if r["bad"]}),
                by_status={},
            )
            for field in ["bad", "alarm", "good"]:
                rr0 = [r for r in part if r[field]]
                scores = [r["grade"] for r in rr0 if r["grade"] is not None]
                by[key]["by_status"][field] = dict(
                    n=len(rr0),
                    prior=dict(Counter(r["archived"] or "none" for r in rr0)),
                    valid=len(scores),
                    avg=rr(scores) if scores else None,
                )
        stats[tag] = by
    return stats


def run(out):
    out.mkdir()
    root = out.parent
    for p, v in load(root / "fit01/lock.json").items():
        assert sha(Path(p)) == v
    table = {}
    audit = labels(root, "audit")
    import re

    byfreq = defaultdict(list)
    for pool in ("main", "six", "four"):
        records, freq = operations(root, pool)
        size = 4 if pool == "four" else 6
        for i, q in {(r["i"], r["q"]) for r in records}:
            for a, b in [(a, b) for a, b in freq if a == i]:
                byfreq[q, b].append(1.0 - freq[a, b] / size)
    for seed in SEEDS:
        pred = read(root / "fit01" / str(seed) / "pred.jsonl")
        data = []
        for r, s in zip(audit, pred, strict=True):
            assert (r["q"], r["key"]) == (s["q"], s["key"])
            a, op, b = re.fullmatch(r"(\d+)([-+*/])(\d+)", r["key"]).groups()
            baseline = float(op == "/" and (not int(b) or int(a) % int(b) != 0))
            data.append(
                dict(
                    **r,
                    p=dict(
                        **s["p"],
                        accept=0.0,
                        divide=baseline,
                        frequency=rr(byfreq[r["q"], r["key"]]),
                    ),
                )
            )
        write(out / (str(seed) + ".jsonl"), data)
        table[seed] = compare(data)
        print(
            seed,
            {
                k: round(t["overall"]["mean"], 3)
                for k, t in table[seed]["arms"].items()
                if k.endswith("3") or k in ["supervised", "kept", "frequency"]
            },
        )
        if seed == 1216:
            dump(out / "cross.json", human(root, out, data))
            alt = {
                k: compare([r for r in data if not reject(r)])
                for k, reject in [
                    ("no_ratio", lambda r: r["q"] == "3816" and r["key"] == "3240/90"),
                    ("no_both", lambda r: r["q"] in ("3816", "2287")),
                ]
            }
            dump(out / "sensitivity.json", alt)
    dump(out / "summary.json", table)
    dump(
        out / "receipt.json",
        dict(
            audit=sha(LAB / "audit.txt"),
            script=sha(Path(__file__)),
            prior=sha(EXTERNAL / "results.json"),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
