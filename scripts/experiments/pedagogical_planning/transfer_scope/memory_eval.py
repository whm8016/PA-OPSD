from collections import Counter
from pathlib import Path

import numpy as np

from ..event_readout.learn import digits, norm
from .common import go, lines, load, old, read, sha, write


def run(out, folder):
    f = Path(folder)
    assert load(f / "receipt.json")["predictions"] == sha(f / "predictions.jsonl")
    rows = []
    for v, g in zip(
        read(f / "predictions.jsonl"), read(old / "audit01/paired.jsonl"), strict=True
    ):
        assert (
            v["id"] == g["id"]
            and v["questions"] == g["qs"]
            and v["old"] == [u["answer"] for u in g["memory"]["released"]]
        )
        for j, (a, b, ref) in enumerate(zip(v["old"], v["new"], g["ref"], strict=True)):
            ans = b["answer"]
            changed = norm(a) != norm(ans)
            exact = [int(norm(x) == norm(ref)) for x in [a, ans]]
            num = [
                int(bool(digits(ref)) and digits(x) == digits(ref)) for x in [a, ans]
            ]
            rows.append(
                {
                    "id": v["id"],
                    "qid": g["qid"],
                    "cluster": g["cluster"],
                    "split": g["split"],
                    "index": j,
                    "q": v["questions"][j],
                    "gold": ref,
                    "base": a,
                    "candidate": ans,
                    "op": b["op"],
                    "p": b["confidence"],
                    "changed": changed,
                    "exact": exact,
                    "numeric": num,
                    "calls": 2 - sum(exact) if changed else 0,
                }
            )
    lines(out / "all.jsonl", rows)
    lines(out / "changed.jsonl", [r for r in rows if r["changed"]])
    info = {}
    for split in ["stage2", "dev"]:
        subset = [r for r in rows if r["split"] == split]
        assert len(subset) == 420
        groups = {}
        for name, k in [("all", None), ("Q1", 0), ("Q2", 1), ("Q3", 2)]:
            x = [r for r in subset if k is None or k == r["index"]]
            groups[name] = {
                "n": len(x),
                "changed": sum(r["changed"] for r in x),
                "requests": sum(r["calls"] for r in x),
                "exact": np.sum([r["exact"] for r in x], 0).tolist(),
                "numeric": np.sum([r["numeric"] for r in x], 0).tolist(),
                "edited": Counter(r["op"] for r in x if r["changed"]),
                "abstention": sum(r["candidate"] == "Unknown" for r in x),
                "new_abstain_known": sum(
                    r["op"] == "abstain"
                    and r["changed"]
                    and not r["gold"].startswith(("Unknown", "未知"))
                    for r in x
                ),
            }
        info[split] = groups
        print(split, groups)
    write(out / "metrics.json", info)


if __name__ == "__main__":
    go(run)
