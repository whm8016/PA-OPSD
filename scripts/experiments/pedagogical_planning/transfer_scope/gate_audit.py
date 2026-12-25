"""Frozen gate sensitivity only. No answer replacement or semantic scoring."""

from pathlib import Path

import joblib
import numpy as np

from .common import go, lines, load, read, sha, write
from .remember import flags, history, ids, score, signals


def run(out, folder):
    p = Path(folder)
    model = joblib.load(p / "m01/model.joblib")
    cut = load(p / "m01/selection.json")["threshold"]
    m = list(read(p / "data01/samples.jsonl"))[420:]
    hist = list(read(p / "data01/public.jsonl"))[420:]
    ref = list(read(p / "m01/predictions.jsonl"))
    rows = []
    for j, (r, h, v) in enumerate(zip(m, hist, ref, strict=True)):
        assert r["id"] == h["id"] == v["id"] and v["questions"] == r["qs"]
        peers = [i for i, s in enumerate(m) if i != j and s["split"] == r["split"]
                 and s["qid"] == r["qid"] and s["cluster"] == r["cluster"]]
        ev = history(h)
        for k, q in enumerate(r["qs"]):
            selected = set(ids(q))
            record = {"id": r["id"], "split": r["split"], "index": k,
                      "edited_abstain": v["new"][k]["op"] == "abstain"
                      and v["old"][k].strip() != "Unknown"}
            cases = {"own": ev}
            if peers:
                peer = peers[0]
                cases["swap"] = history(hist[peer])[:-1] + [ev[-1]]
                record["peer"] = m[peer]["id"]
            if (len(selected) == 1 and ev[-1]["qid"] not in selected
                    and sum(t["qid"] in selected for t in ev) == 1):
                cases["remove"] = [t for t in ev if t["qid"] not in selected]
            prob = score(model, [signals(q)] * len(cases),
                         np.array([flags(q, e) for e in cases.values()]))
            record.update(zip(cases, map(float, prob), strict=True))
            assert abs(record["own"] - v["new"][k]["confidence"]) < 1e-7
            rows.append(record)
    lines(out / "probes.jsonl", rows)
    assert len(rows) == 840
    result = {}
    for split in sorted({r["split"] for r in rows}):
        for k in range(3):
            block = [r for r in rows if r["split"] == split and r["index"] == k]
            assert len(block) == 140
            for key in ("swap", "remove"):
                tested = [r for r in block if key in r]
                result[f"{split}_Q{k+1}_{key}"] = {
                    "n": len(tested),
                    "was_high": sum(r["own"] >= cut for r in tested),
                    "up": sum(r["own"] < cut <= r[key] for r in tested),
                    "down": sum(r[key] < cut <= r["own"] for r in tested),
                    "changed_abstains": sum(r["edited_abstain"] for r in tested),
                    "changed_still_high": sum(r["edited_abstain"] and r[key] >= cut for r in tested),
                }
    write(out / "summary.json", {"threshold": cut, "model": sha(p / "m01/model.joblib"),
          "groups": result})
    print(result)


if __name__ == "__main__":
    go(run)
