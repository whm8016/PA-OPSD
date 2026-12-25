"""Post-lock only. A caller must supply explicit first-reader export paths."""

import shutil
from collections import Counter

from . import SAMPLE, SRC, TOTAL, N, dump, freeze, lines, log, rows, sha, stage
from .panel import load
from .review import chain, open_deck, validate_code


def metrics(pairs):
    if not pairs:
        raise ValueError("No paired decisions")

    def score(values, kinds, kappa):
        n = len(values)
        table = Counter(values)
        exact = sum(table[a, a] for a in kinds)
        counts = {a: {b: table[a, b] for b in kinds} for a in kinds}
        assert sum(sum(d.values()) for d in counts.values()) == n
        result = {
            "n": n,
            "matches": exact,
            "agreement": exact / n,
            "first_rows_second_columns": counts,
        }
        if kappa:
            x = Counter(a for a, _ in values)
            y = Counter(b for _, b in values)
            product = sum(x[k] * y[k] for k in kinds)
            result["expected"] = product / (n * n)
            result["kappa"] = (
                (n * exact - product) / (n * n - product) if product != n * n else None
            )
        return result

    exact = sum(a == b for a, b in pairs)
    return {
        "double_code": {
            "n": len(pairs),
            "matches": exact,
            "agreement": exact / len(pairs),
        },
        "main": score([(a[0], b[0]) for a, b in pairs], "EDUP", True),
        "error": score(
            [
                ("E" if a[0] == "E" else "other", "E" if b[0] == "E" else "other")
                for a, b in pairs
            ],
            ("E", "other"),
            True,
        ),
        "disclosure": score([(a[1], b[1]) for a, b in pairs], "ncfw", False),
    }


def complete(last):
    second, mapping, names = chain(last, True)
    if len(names) != TOTAL or len(mapping) != N * TOTAL:
        raise ValueError("Wait until all second-reader labels are sealed")
    _, _, selection = load()
    expected = {(n, s["ix"], s["q"]) for n in names for s in selection}
    assert {(r["group"], r["ix"], r["q"]) for r in mapping} == expected
    assert set(second) == {r["key"] for r in mapping}
    return second, mapping


def combine(first, second, mapping):
    if first.keys() != second.keys() or first.keys() != {r["key"] for r in mapping}:
        raise ValueError("Missing or extra decisions in the paired set")
    by_key = {}
    for k, b in second.items():
        a = first[k]
        assert a["q"] == b["q"]
        by_key[k] = (a["main"] + a["disclosure"], b["main"] + b["disclosure"])
    return {
        "by_occurrence": metrics([by_key[x["key"]] for x in mapping]),
        "by_unique": metrics(list(by_key.values())),
    }, by_key


def compare(dest, last, first_paths):
    # The complete seal and exact panel mapping are verified before the caller-supplied file is opened.
    second, mapping = complete(last)
    texts = {}
    decks = {r["key"]: r["q"] for r in mapping}
    prior = last
    from . import signed

    while prior != "-":
        meta = signed(stage(prior), "locked.json")
        head, page, idx = open_deck(stage(meta["deck"]))
        for r in idx:
            if r["j"] is None:
                continue
            x = page[r["j"] - 1]
            assert texts.setdefault(r["key"], x) == x
        prior = head["previous"]
    assert texts.keys() == second.keys()
    first = {}
    proof = []
    for f in first_paths:
        proof.append({"name": f.name, "sha": sha(f)})
        for row in rows(f):
            key = row["key"]
            if key not in second:
                continue
            x = {
                k: row[k]
                for k in ("key", "q", "main", "disclosure", "excerpt", "reason")
            }
            assert x["q"] == decks[key]
            validate_code(
                x["main"] + x["disclosure"],
                x["excerpt"],
                x["reason"],
                texts[key]["answer"],
            )
            if key in first and (first[key]["main"], first[key]["disclosure"]) != (
                x["main"],
                x["disclosure"],
            ):
                raise ValueError("Conflicting decisions for the same first-reader key")
            first.setdefault(key, x)
    report, pairs = combine(first, second, mapping)
    freq = Counter(r["key"] for r in mapping)
    disagreement = [
        {
            "key": k,
            "q": second[k]["q"],
            "n": freq[k],
            **texts[k],
            "first": first[k],
            "second": second[k],
        }
        for k, (a, b) in pairs.items()
        if a != b
    ]
    lines(dest / "differences.jsonl", disagreement)
    lines(
        dest / "occurrences.jsonl",
        [dict(r, first=pairs[r["key"]][0], second=pairs[r["key"]][1]) for r in mapping],
    )
    dump(dest / "agreement.json", report)
    shutil.copyfile(SRC / "agreement.py", dest / "agreement.py")
    receipt = freeze(
        dest,
        "complete.json",
        ["agreement.json", "differences.jsonl", "occurrences.jsonl", "agreement.py"],
        first=proof,
        second=sha(stage(last) / "locked.json"),
        sample=sha(SAMPLE / "frozen.json"),
        repeated=len(mapping),
        unique=len(second),
        api=0,
        gpu=0,
    )
    log(dest, "comparison_ready", receipt=receipt)
    print(
        {
            "pairs": len(mapping),
            "unique": len(second),
            "different_codes": len(disagreement),
            "receipt": receipt,
        }
    )
