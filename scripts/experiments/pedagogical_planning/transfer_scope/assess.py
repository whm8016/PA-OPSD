from pathlib import Path

from ..event_readout.score import compare, metrics
from .common import LABELS, go, lines, load, old, read, sha, write


def run(out, folder):
    p = Path(folder)
    meta = load(p / "receipt.json")
    assert sha(p / "predictions.jsonl") == meta["digest"]
    rows = []
    for r, s, z in zip(
        read(old / "audit01/paired.jsonl"),
        read(p / "predictions.jsonl"),
        list(read(p.parent / "replay03/all.jsonl"))[420:],
        strict=True,
    ):
        assert r["id"] == s["id"] == z["id"] and z["gold"] == r["gold"]
        pred = {k: LABELS[v] for k, v in s["diagnosis"].items()}
        pred.update(
            {
                k: r["diagnosis"][k]
                for k in [
                    "released",
                    "strict",
                    "prefix",
                    "strict_joint",
                    "prefix_joint",
                ]
            }
        )
        rows.append(
            {
                "id": r["id"],
                "qid": r["qid"],
                "cluster": r["cluster"],
                "split": r["split"],
                "seen": r["seen"],
                "n": r["n"],
                "gold": r["gold"],
                "diagnosis": pred,
                "margin": s["margin"],
                "ties": z["related_tie"],
            }
        )
    lines(out / "paired.jsonl", rows)
    info = {}
    for split in ["stage2", "dev"]:
        a = [r for r in rows if r["split"] == split]
        assert len(a) == 140
        result = {k: metrics(a, k) for k in a[0]["diagnosis"]}
        comparisons = {}
        for v in ["strict", "prefix"]:
            for key in ["released", v, v + "_no_table", v + "_joint"]:
                comparisons[v + "_with_table vs " + key] = compare(
                    a, v + "_with_table", key
                )
            for key in ["released", v, v + "_control", v + "_with_table", v + "_joint"]:
                comparisons[v + "_calibrated vs " + key] = compare(
                    a, v + "_calibrated", key
                )
        sub = {
            k: {
                name: metrics([r for r in a if fn(r)], name)
                for name in (
                    "strict_with_table",
                    "prefix_with_table",
                    "prefix_no_table",
                    "released",
                )
            }
            for k, fn in [
                ("no_ties", lambda r: r["n"] == 199),
                ("unseen", lambda r: not r["seen"]),
            ]
        }
        info[split] = {"results": result, "comparisons": comparisons, "subset": sub}
        print(
            split,
            [
                (
                    k,
                    v["correct"],
                    round(v["macro"], 4),
                    v["cm"][3][3],
                    sum(l[3] for l in v["cm"]),
                )
                for k, v in result.items()
            ],
        )
    write(out / "metrics.json", info)


if __name__ == "__main__":
    go(run)
