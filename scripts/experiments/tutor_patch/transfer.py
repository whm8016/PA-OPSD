"""Read-only transfer to naturally occurring answers. No new grades or tuning."""

import sys
from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
import numpy as np
from .contrast import H, load, dump, write, digest, rows, score
from .analyze import win, interval
from ..tutor_handoff.pack import ends


def run(out):
    out.mkdir()
    root = out.parent
    prior = H.parent / "tutor_operation_20261216_r1/review01"
    for f in [
        prior / "lock.json",
        root / "stable01/lock.json",
        root / "cfit01/lock.json",
    ]:
        for file, h in load(f).items():
            assert digest(Path(file)) == h
    models = load(root / "cfit01/weights.json")
    coeff = {k: (k.split("_")[0], v["w"]) for k, v in models.items()}
    for m in ("live", "fixed", "no_task", "len", "random", "shuffle"):
        kind = m if m in ("no_task", "len") else "rich"
        names = load(root / f"stable01/{kind}_features.json")
        w = load(root / f"stable01/1216/{m}.json")["weights"]["3"]
        coeff[m] = (kind, dict(zip(names, w, strict=True)))
    dev = rows(H / "pack02/all.jsonl")[:140]
    prior_votes = {
        (x["i"], x["arm"]): x for x in rows(root / "stable01/1216/pred.jsonl")
    }
    summary = {}
    for panel in ["old", "graded"]:
        group = defaultdict(list)
        for row in rows(prior / (panel + ".jsonl")):
            i = row["i"] + (panel == "graded")
            x = dev[i - 1]
            assert x["q"] == row["q"] and not x["image"]
            t = row["text"] if panel == "old" else row["t"]
            r = dict(t=t, stem=x["stem"], ends=ends(t))
            risks = {m: score(r, kind, w)["risk"] for m, (kind, w) in coeff.items()}
            risks.update(short=len(t), long=-len(t))
            if panel == "old" and row["j"] == 0:
                assert x["t"] == t
                assert (
                    abs(
                        prior_votes[i, "joint42"]["pred"]["live3"]["risk"]
                        - risks["live"]
                    )
                    < 1e-9
                )
            group[i].append(
                dict(
                    i=i,
                    q=row["q"],
                    label=row["label"],
                    text=t,
                    risk=risks,
                    grade=row.get("grade"),
                    source=row.get("j", row.get("code")),
                )
            )
        assert len(group) == (36 if panel == "old" else 13)
        assert all(len(a) == (6 if panel == "old" else 15) for a in group.values())
        if panel == "old":
            assert all(
                [x["source"] for x in a] == list(range(6)) for a in group.values()
            )
        write(out / (panel + ".jsonl"), [r for g in group.values() for r in g])
        table = {}
        for m in risks:
            qs = []
            means = []
            num = 0
            choices = []
            deltas = []
            for i, g in group.items():
                chosen = min(g, key=lambda x: x["risk"][m])
                choices.append(chosen["label"])
                if panel == "old":
                    orig = g[0]["grade"]
                    alt = chosen["grade"]
                    deltas.append(
                        [0, 0]
                        if chosen is g[0]
                        else [(alt or 1) - (orig or 5), (alt or 5) - (orig or 1)]
                    )
                e = [x for x in g if x["label"] == "E"]
                b = [x for x in g if x["label"] == "G"]
                if not e or not b:
                    continue
                qs.append(g[0]["q"])
                pairs = [
                    win(round(x["risk"][m], 10), round(y["risk"][m], 10))
                    for x, y in product(e, b)
                ]
                means.append(float(np.mean(pairs)))
                num += len(pairs)
            table[m] = dict(
                person=interval(qs, means),
                pairs=num,
                selected=Counter(choices),
                delta=np.mean(deltas, axis=0).tolist() if deltas else None,
            )
        summary[panel] = dict(
            first=Counter(a[0]["label"] for a in group.values())
            if panel == "old"
            else None,
            table=table,
        )
        for m in ("rich_both", "live", "fixed", "short", "long"):
            x = table[m]
            print(panel, m, round(x["person"]["mean"], 3), x["selected"], x["delta"])
    dump(out / "results.json", summary)
    dump(
        out / "inputs.json",
        {
            str(f): digest(f)
            for f in [
                prior / "old.jsonl",
                prior / "graded.jsonl",
                root / "迁移约定.md",
                Path(__file__),
            ]
        },
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
