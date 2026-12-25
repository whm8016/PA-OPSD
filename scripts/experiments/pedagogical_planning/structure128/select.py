"""Lock a parent without using any new development predictions."""

import sys, shutil
from collections import Counter
from .build import ROOT, save, load, sha


def evaluate(d):
    result = load(d / "review.json")
    assert result["steps"] == 63
    a = load(d / "step63.json")
    stats = []
    for subset in [a, [v for v in a if v["fresh"]]]:
        rel = [v for v in subset if v["task"] == "relation"]
        actual = Counter(v["target"] for v in rel)
        pred = Counter(v["pick"] for v in rel)
        tp = Counter(v["pick"] for v in rel if v["ranked"])
        scores = {
            k: 2 * tp[k] / (actual[k] + pred[k]) for k in ["同构", "变式", "步骤"]
        }
        hits = Counter(
            v["i"] for v in subset if v["task"].startswith("choose") and v["ranked"]
        )
        stats.append(
            dict(
                n=len(rel),
                labels=actual,
                predictions=pred,
                tp=tp,
                f1=scores,
                macro=sum(scores.values()) / 3,
                both=sum(x == 2 for x in hits.values()),
            )
        )
    return stats


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    x, y = [
        load(ROOT / f"{name}/payload/train.json") for name in ("math01", "balanced01")
    ]
    assert len(x) == len(y) == 252 and all(
        a["task"] == b["task"] == "relation" or a == b
        for a, b in zip(x, y, strict=True)
    )
    assert {v["i"] for v in x} == {v["i"] for v in y}
    for f in ["test.json", "worker.py", "pin.json"]:
        assert sha(ROOT / "math01/payload" / f) == sha(ROOT / "balanced01/payload" / f)
    a, b = [ROOT / f"{name}_read01" for name in ("math", "balanced")]
    # Both arms start at the identical base. Only math01 measured the shared zero-step predictions.
    assert load(a / "review.json")["initial"] == load(b / "review.json")["initial"]
    assert (
        load(ROOT / "math01/payload/config.json")["before"]
        and not load(ROOT / "balanced01/payload/config.json")["before"]
    )
    for key in ["lr", "seed", "accum", "resume"]:
        assert (
            load(ROOT / "math01/payload/config.json")[key]
            == load(ROOT / "balanced01/payload/config.json")[key]
        )
    s, t = evaluate(a), evaluate(b)
    parent = (
        "balanced01"
        if t[0]["macro"] > s[0]["macro"] and t[0]["both"] >= s[0]["both"]
        else "math01"
    )
    summary = dict(plan=sha(ROOT / "对照约定.md"), math=s, balanced=t, parent=parent)
    save(out / "selection.json", summary)
    print(summary)
