"""Audit matched training and separate input changes from a change of adapter."""

import sys, shutil, traceback
from collections import Counter
from .job import ROOT
from .prepare import load, save, rows, sha, line
from .review import summary


def check(s, r):
    assert load(s / "samples.json") == load(r / "samples.json")
    a, b = s / "payload", r / "payload"
    for n in ("test.json", "worker.py", "pin.json"):
        assert sha(a / n) == sha(b / n)
    ca, cb = load(a / "config.json"), load(b / "config.json")
    assert ca.pop("arm") == "state" and cb.pop("arm") == "raw"
    for f in (ca, cb):
        del f["files"]["train.json"]
        del f["before"]  # Optional extra no-grad read of the identical initialization.
    assert ca == cb
    z = Counter()
    for x, y in zip(load(a / "train.json"), load(b / "train.json"), strict=True):
        if x["task"] == "memory":
            assert x == y
        else:
            assert x["task"] == "state" and y["task"] == "raw"
            assert {k: v for k, v in x.items() if k not in ("task", "prompt")} == {
                k: v for k, v in y.items() if k not in ("task", "prompt")
            }
            assert len(x["prompt"]) > len(y["prompt"])
        z[x["task"]] += 1
    assert z["state"] == z["memory"] == 64
    return z


def run(out, first, second, *scores):
    s, r = ROOT / first, ROOT / second
    conf = dict(by_task=check(s, r), source=[first, second], api=0, seed=42)
    save(out / "config.json", conf)
    shutil.copy(s / "samples.json", out)
    if not scores:
        return
    assert len(scores) == 2
    results = {}
    agg = {}
    for k, p, name in zip(("S", "R"), (s, r), scores, strict=True):
        metrics = load(ROOT / name / "metrics.json")
        update = load(p / "result/update.json")
        assert update == metrics["update"] and update["steps"] == 32
        results[k] = {
            (x["i"], x["task"]): x
            for x in rows(ROOT / name / "checked.jsonl")
            if x["step"] == update["steps"]
        }
        agg[k] = metrics
    assert results["S"].keys() == results["R"].keys() and len(results["S"]) == 96
    assert agg["S"]["update"]["initial"] == agg["R"]["update"]["initial"]
    full = {}
    with (out / "changes.jsonl").open("x", encoding="utf8") as f:
        for split in ["hold", "dev"]:
            ix = [
                i
                for (i, t), x in results["S"].items()
                if x["split"] == split and t == "raw"
            ]
            assert len(set(ix)) == 16
            comparison = {}
            for k in ["S", "R"]:
                for task in ["state", "raw", "memory"]:
                    a = [results[k][i, task] for i in ix]
                    d = summary(a)
                    if task != "memory":
                        d.update(
                            distribution=Counter(v["d"] for v in a),
                            choices=Counter(v["ev"] for v in a),
                        )
                    comparison[k + "_" + task] = d
            for k, t, l, u in [
                ("R", "raw", "S", "state"),
                ("S", "raw", "S", "state"),
                ("R", "raw", "R", "state"),
                ("R", "raw", "S", "raw"),
                ("R", "state", "S", "state"),
            ]:
                pairs = []
                for i in ix:
                    a, b = results[k][i, t], results[l][i, u]
                    assert a["gold"] == b["gold"] and a["ref"] == b["ref"]
                    entry = dict(
                        i=i,
                        split=split,
                        ref=a["gold"],
                        before=k + t,
                        after=l + u,
                        old=a["d"],
                        new=b["d"],
                        ev0=a["ev"],
                        ev1=b["ev"],
                        delta=int(b["hit"]) - int(a["hit"]),
                    )
                    line(f, entry)
                    pairs.append(entry)
                comparison[k + t + "->" + l + u] = dict(
                    fix=sum(v["delta"] == 1 for v in pairs),
                    breaks=sum(v["delta"] == -1 for v in pairs),
                    changed=sum(v["old"] != v["new"] for v in pairs),
                )
            full[split] = comparison
    save(out / "results.json", full)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        run(out, *sys.argv[2:])
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
    (out / "status").write_text("complete")
