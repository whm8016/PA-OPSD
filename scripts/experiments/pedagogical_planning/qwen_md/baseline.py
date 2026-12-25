"""Replay released Harness predictions on the exact pilot IDs. Separate from Qwen inference."""

from .job import ROOT
from .prepare import PRIOR, save, rows, load, sha, line
from .review import summary
import sys, shutil, traceback


def run(o):
    a = PRIOR / "eval02/paired.jsonl"
    b = PRIOR / "meval01/all.jsonl"
    byid = {r["id"]: r for r in rows(a)}
    memory = {(r["id"], r["index"]): r for r in rows(b)}
    refs = list(rows(ROOT / "data04/local_only.jsonl"))
    panel = load(ROOT / "check01/samples.json")
    save(
        o / "config.json",
        dict(panel=panel, api=0, sources={str(f): sha(f) for f in [a, b]}),
    )
    result = {}
    with (o / "paired.jsonl").open("x", encoding="utf8") as f:
        for arm in ("released", "strict"):
            g = []
            for i in panel["test"]:
                r = refs[i]
                k = r["id"]
                if r["split"] != "dev":
                    continue
                item = byid[k]
                assert (
                    item["gold"] == r["diagnosis"]
                    and item["qid"] == r["q"]
                    and item["split"] == "dev"
                )
                pred = item["diagnosis"][arm]
                exact = []
                for j in range(3):
                    ref = r["memory"][r["order"].index(j)]
                    m = memory[k, j]
                    assert ref == m["gold"]
                    exact.append(
                        bool(m["base"].strip()) and m["base"].strip() == ref.strip()
                    )
                z = dict(
                    i=i,
                    task=arm,
                    valid=True,
                    ended=True,
                    d=pred,
                    gold=item["gold"],
                    hit=item["gold"] == pred,
                    em=exact,
                )
                line(f, z)
                g.append(z)
            assert len(g) == 16
            # Reuse the same four-class matrix definition while leaving evidence unscored.
            m = summary(
                [dict(**z, reviewed=None, offered=False, correct_fact=False) for z in g]
            )
            result[arm] = {
                k: m[k]
                for k in ("n", "correct", "macro", "recall", "support", "matrix")
            }
            if arm == "released":
                result["memory_exact"] = [sum(z["em"][i] for z in g) for i in range(3)]
    save(o / "metrics.json", result)
    print(result)


if __name__ == "__main__":
    o = ROOT / sys.argv[1]
    o.mkdir()
    shutil.copy(__file__, o)
    try:
        run(o)
    except Exception:
        (o / "status").write_text("failed")
        (o / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
    (o / "status").write_text("complete")
