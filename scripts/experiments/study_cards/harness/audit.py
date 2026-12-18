"""Clustered paired uncertainty, Memory audit, matched-budget ablations and full denominators."""

import re

import numpy as np

from .experiment import data, dump, inputs, lines, root, start, summary
from .harness import classifier, combine
from .verify import mem, swap

verified = root / "harness_verify_20261216_r2"


def paired(rows, before, after):
    q, j = np.unique([r["qid"] for r in rows], return_inverse=True)
    b = np.array(before, int)
    a = np.array(after, int)
    assert len(rows) == len(b) == len(a)
    denom = np.bincount(j)
    d = np.bincount(j, weights=a - b)
    idx = np.random.default_rng(42).integers(len(q), size=(10000, len(q)))
    lo, hi = np.quantile(d[idx].sum(1) / denom[idx].sum(1), [0.025, 0.975])
    return {
        "n": len(rows),
        "clusters": len(q),
        "base": int(b.sum()),
        "new": int(a.sum()),
        "win": int((a > b).sum()),
        "loss": int((a < b).sum()),
        "delta": float((a - b).mean()),
        "ci": [lo, hi],
    }


def macro(rows, pred):
    y = [r["gold"] for r in rows]
    z = summary(y, pred)
    for c in z["classes"].values():
        c["recall"] = c["correct"] / max(1, c["support"])
    labels = list(z["classes"])

    def conf(v):
        m = np.zeros((len(rows), 4, 4), int)
        for i, (g, p) in enumerate(zip(y, v, strict=True)):
            m[i, labels.index(g), labels.index(p)] = 1
        q, j = np.unique([r["qid"] for r in rows], return_inverse=True)
        M = np.zeros((len(q), 4, 4), int)
        np.add.at(M, j, m)
        samples = np.random.default_rng(42).multinomial(
            len(q), [1 / len(q)] * len(q), size=10000
        )
        A = (samples @ M.reshape(len(q), 16)).reshape(-1, 4, 4)
        return (
            2 * np.diagonal(A, axis1=1, axis2=2) / np.maximum(1, A.sum(1) + A.sum(2))
        ).mean(1)

    old = [r["old"] for r in rows]
    z["ci_macro_delta"] = np.quantile(conf(pred) - conf(old), [0.025, 0.975]).tolist()
    z["paired"] = paired(rows, np.array(old) == y, np.array(pred) == y)
    return z


def numeric(s):
    s = re.sub(r"20\d\d[年-]\d{1,2}[月-]\d{1,2}日?", "", s)
    return sorted(int(x) for x in re.findall(r"\d+", s))


def run(out):
    data_gold = [
        r["gold"]
        for r in data.read_jsonl(root / "harness_choice_20261216_r1/paired.jsonl")
    ]
    R, _ = inputs()
    rank = data.read_jsonl(swap / "paired.jsonl")
    pub = data.read_jsonl(verified / "public_readout.jsonl")
    memory = data.read_jsonl(mem / "paired.jsonl")
    diag = data.read_jsonl(classifier / "paired.jsonl")
    by = {r["id"]: r for r in R}
    results = {}
    for r in rank:
        src = by[r["id"]]
        pos = {p["pos"]: p for p in src["pool"]}
        for view in ("orig", "swap"):
            a = r[view]
            a["hybrid"] = combine(a)
            a["lex_joint"] = combine(a, ["bm25", "joint", "joint"])
            a["lex_stable"] = combine(a, ["bm25", "stable", "stable"])
            a["lex_tag_joint"] = combine(a, ["bm25", "knowledge_overlap", "joint"])
        last = [j for j, p in pos.items() if p["x"][3]][::-1]
        r["orig"]["recent"] = last[:3]
        r["orig"]["lex_recent"] = combine(
            {**r["orig"], "recent": last}, ["bm25", "recent", "recent"]
        )
        r["orig"]["card"] = src["card"][:3]
        r["orig"]["recency_only"] = [j for j in pos][::-1][:3]
        if r["index"] < 420:
            continue
        i = r["index"] - 420
        d = pub[i]
        assert (
            d["id"] == r["id"] == memory[i]["id"]
            and d["positions"] == r["orig"]["hybrid"]
        )
        r["old"] = d["baseline"]
        r["pred"] = d["prediction"]
        r["gold"] = data_gold[i]
        r["ties"] = src["ties"]
        r["memory"] = memory[i]
        if i >= 140:
            assert r["id"] == diag[i - 140]["id"]
            r["alternatives"] = diag[i - 140]["diag"]
    lines(out / "paired.jsonl", rank)
    dump(
        out / "manifest.json",
        {
            "ids": [r["id"] for r in rank],
            "seed": 42,
            "bootstrap": 10000,
            "judge": 0,
            "inputs": {
                str(p): data.digest(p)
                for p in [
                    swap / "paired.jsonl",
                    verified / "public_readout.jsonl",
                    mem / "paired.jsonl",
                    classifier / "paired.jsonl",
                ]
            },
        },
    )
    for part, rows in [
        ("method84", rank[:84]),
        ("stage", rank[84:224]),
        ("dev", rank[224:]),
    ]:
        z = {}
        for head in ["method"] if part == "method84" else ["reason", "content"]:
            eligible = [r for r in rows if r[head]]
            metrics = {}
            for v in ["orig", "swap"]:
                for key in eligible[0][v]:

                    def hits(method, k, items, view=v, task=head):
                        return [
                            bool(set(r[task]) & set(r[view][method][:k])) for r in items
                        ]

                    metrics[v + "_" + key] = paired(
                        eligible,
                        hits("alternating", 3, eligible),
                        hits(key, 3, eligible),
                    )
                    metrics[v + "_" + key]["at1_2"] = [
                        sum(hits(key, k, eligible)) for k in (1, 2)
                    ]
                    metrics[v + "_" + key]["all"] = len(rows)
                    metrics[v + "_" + key]["returned3"] = sum(
                        len(r[v][key]) >= 3 for r in rows
                    )
            z[head] = metrics
            print(
                part,
                head,
                {
                    k: (a["new"], [round(t, 3) for t in a["ci"]])
                    for k, a in metrics.items()
                    if k
                    in (
                        "orig_alternating",
                        "orig_joint",
                        "orig_hybrid",
                        "orig_lex_recent",
                        "orig_lex_tag_joint",
                        "orig_stable",
                        "swap_hybrid",
                        "orig_card",
                    )
                },
            )
        if part != "method84":
            z["diag"] = {k: macro(rows, [r[k] for r in rows]) for k in ("old", "pred")}
            if part == "dev":
                z["alt"] = {
                    k: macro(rows, [r["alternatives"][k] for r in rows])
                    for k in rows[0]["alternatives"]
                }
            for flag in [0, 1]:
                sub = [r for r in rows if int(bool(r["ties"])) == flag]
                z["ties" + str(flag)] = paired(
                    sub,
                    [r["gold"] == r["old"] for r in sub],
                    [r["gold"] == r["pred"] for r in sub],
                )
            z["memory"] = {}
            for j in range(3):
                b = [r["memory"]["before_exact"][j] for r in rows]
                a = [r["memory"]["after_exact"][j] for r in rows]
                z["memory"][str(j + 1)] = paired(rows, b, a)
            for kind, items in [
                ("all", rows),
                (
                    "executed",
                    [
                        r
                        for r in rows
                        if any(
                            e["k"] == 1 and e["op"] != "normalize_abstain"
                            for e in r["memory"]["edits"]
                        )
                    ],
                ),
            ]:
                check = []
                for key in ("before", "after"):
                    check.append(
                        [
                            bool(numeric(r["memory"]["ref"][1]))
                            and numeric(r["memory"][key][1])
                            == numeric(r["memory"]["ref"][1])
                            for r in items
                        ]
                    )
                z["memory"]["q2_digits_" + kind] = paired(items, *check)
            print(
                part,
                z["diag"]["pred"]["paired"],
                z["diag"]["pred"]["ci_macro_delta"],
                z["memory"]["q2_digits_executed"],
            )
        results[part] = z
    dump(out / "summary.json", results)


if __name__ == "__main__":
    start(run)
