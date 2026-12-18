"""Score the frozen location decisions and matched edits. Does not use any judge output."""

from pathlib import Path
from collections import Counter
import sys
import numpy as np
from sklearn.metrics import average_precision_score
from .prepare import H, dump, load, rows, digest, write, salt
from ..tutor_handoff.evaluate import interval
from ..tutor_handoff.learn import SEEDS
from .clean import screened as read_tags


def win(x, y):
    return float(x > y) + 0.5 * int(x == y)


def metrics(data, m):
    e = np.array([x["e"] for x in data])
    p = np.array([x["pred"][m]["pos"] for x in data])
    rr = [x["pred"][m]["risk"] for x in data]
    keys = sorted(range(len(data)), key=lambda j: (-rr[j], salt(1216, data[j]["i"])))[
        :20
    ]
    k = e > 0
    exact = e == p
    return dict(
        n=len(data),
        errors=int(k.sum()),
        exact=int(exact.sum()),
        hit=int((exact & k).sum()),
        false=int((~exact & ~k).sum()),
        binary_hit=int((k & (p > 0)).sum()),
        ap=float(average_precision_score(k, rr)),
        top20=[data[j]["i"] for j in keys],
        top20_error=int(k[keys].sum()),
        top20_exact=int((exact & k)[keys].sum()),
    )


def run(out):
    out.mkdir()
    root = out.parent
    for f, h in load(root / "stable01/lock.json").items():
        assert digest(Path(f)) == h
    labels = {(x["i"], x["arm"]): x for x in rows(H / "verify02/cases.jsonl")}
    plan = rows(root / "prep01/plan.jsonl")
    tr = read_tags(H / "pack02", "train")
    tables = {}
    for seed in SEEDS:
        folder = root / "stable01" / str(seed)
        table = {}
        for mode in ("", "repeat_"):
            logs = [
                load(folder / (mode + k + ".json"))["events"] for k in ("live", "fixed")
            ]
            overlap = []
            for u, w in zip(*logs, strict=True):
                for t in (u, w):
                    if t["round"] > 0:
                        for i, a in enumerate(t["selected"]):
                            n = tr[i]["e"] or len(tr[i]["ends"]) + 1
                            assert 0 <= a < n and a != tr[i]["e"]
                overlap.append(
                    sum(
                        x == y
                        for x, y in zip(u["selected"], w["selected"], strict=True)
                    )
                )
            table[mode + "overlap"] = overlap
        pred = rows(folder / "pred.jsonl")
        maps = {(x["i"], x["arm"]): x for x in pred}
        assert len(maps) == len(pred) == 248
        methods = list(pred[0]["pred"])
        for arm in ("joint42", "joint314"):
            data = [x for x in pred if x["arm"] == arm]
            assert len(data) == 86
            for x in data:
                r = labels[x["i"], arm]
                assert r["q"] == x["q"]
                x["e"] = r["e"]
                for a in x["pred"].values():
                    assert len(a["scores"]) == len(r["ends"]) + 1 and a[
                        "pos"
                    ] == np.argmax(a["scores"])
            qs = [x["q"] for x in data]
            result = {m: metrics(data, m) for m in methods}
            gaps = {}
            for a, b in [
                ("live3", "fixed3"),
                ("live3", "random3"),
                ("live3", "all"),
                ("live3", "len3"),
                ("repeat_live2", "repeat_fixed2"),
            ]:
                dd = [
                    int(x["pred"][a]["pos"] == x["e"])
                    - int(x["pred"][b]["pos"] == x["e"])
                    for x in data
                ]
                gaps[a + "-" + b] = interval(qs, dd) | dict(
                    won=dd.count(1), lost=dd.count(-1)
                )
            table[arm] = dict(methods=result, gaps=gaps)
        controls = []
        for r in plan:
            i = r["i"]
            arms = [maps[i, a] for a in ("joint42", "wording", "fix")]
            assert all(r["q"] == x["q"] for x in arms)
            signs = {}
            for m in methods:
                a, b, c = [x["pred"][m] for x in arms]
                same = len(a["scores"]) == len(b["scores"]) == len(c["scores"])
                j = r["e"]
                bounds = [0] + labels[i, "joint42"]["ends"]
                same = bool(
                    same
                    and any(
                        s["l"] < bounds[j] and s["r"] > bounds[j - 1]
                        for s in r["spans"]
                    )
                )
                signs[m] = dict(
                    original=win(a["risk"], c["risk"]),
                    wording=win(b["risk"], c["risk"]),
                    local=win(b["scores"][j], c["scores"][j]) if same else None,
                    tie=int(b["risk"] == c["risk"]),
                )
            controls.append(dict(i=i, q=r["q"], signals=signs))
        write(out / f"{seed}_pairs.jsonl", controls)
        table["contrasts"] = {}
        for m in methods:
            z = {}
            for k in ("original", "wording", "local"):
                subset = [s for s in controls if s["signals"][m][k] is not None]
                vals = [s["signals"][m][k] for s in subset]
                z[k] = dict(
                    n=len(vals),
                    wins=vals.count(1),
                    ties=vals.count(0.5),
                    mean=float(np.mean(vals)),
                )
                if seed == 1216:
                    z[k]["paired"] = interval([x["q"] for x in subset], vals)
            table["contrasts"][m] = z
        tables[seed] = table
        print(
            seed,
            table["overlap"],
            table["repeat_overlap"],
            [
                table["joint42"]["methods"][m]["exact"]
                for m in ("live3", "fixed3", "random3", "all", "len3")
            ],
        )
    dump(out / "results.json", tables)
    dump(
        out / "inputs.json",
        {
            str(f): digest(f)
            for f in [
                Path(__file__),
                root / "stable01/lock.json",
                H / "verify02/cases.jsonl",
                root / "prep01/plan.jsonl",
            ]
        },
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
