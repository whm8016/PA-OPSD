"""Summarize the four diagnostic runs on identical students; repeated students are retained."""

from .prepare import load, rows, line, save
from .job import ROOT
import shutil, sys, traceback
from collections import Counter


def run(o):
    desc = {
        "base": ("raw01", "raw_eval01", 0),
        "history": ("raw01", "raw_eval01", 32),
        "state": ("state01", "state_eval01", 32),
        "gate": ("gate01", "gate_eval01", 32),
    }
    stages = {}
    scores = {}
    initial = set()
    basepanel = load(ROOT / "check01/samples.json")
    prompts = {}
    mem = None
    for name, (folder, review, step) in desc.items():
        job = ROOT / folder
        d = ROOT / review
        assert load(job / "samples.json") == basepanel
        assert (
            load(job / "returned.json")["exit"] == 0
            and load(d / "metrics.json")["api"] == 0
        )
        initial.add(load(job / "result/update.json")["initial"])
        cfg = load(job / "payload/config.json")
        assert cfg["accum"] == 4 and cfg["lr"] == 0.0001 and cfg["seed"] == 42
        for part in ["train", "test"]:
            inputs = load(job / "payload" / (part + ".json"))
            ms = [r for r in inputs if r["task"] == "memory"]
            if part in prompts:
                assert prompts[part] == ms
            else:
                prompts[part] = ms
        data = {
            (r["i"], r["task"]): r
            for r in rows(d / "checked.jsonl")
            if r["step"] == step
        }
        assert len(data) == 96
        stages[name] = data
        scores[name] = {
            k: v
            for k, v in load(d / "metrics.json")["stats"].items()
            if k.startswith(str(step) + "_")
        }
    assert len(initial) == 1
    save(o / "config.json", dict(desc=desc, initial=list(initial), seeds=[42], api=0))
    result = {}
    pre = {
        r["i"]: r for r in rows(ROOT / "base01/paired.jsonl") if r["task"] == "released"
    }
    with (o / "panel.jsonl").open("x", encoding="utf8") as f:
        for split in ["hold", "dev"]:
            ids = [
                i
                for i in basepanel["test"]
                if stages["state"][i, "state"]["split"] == split
            ]
            assert len(ids) == 16
            for i in ids:
                cand = {
                    k + "_" + t: dict(
                        answer=a[i, t]["text"],
                        right=a[i, t]["hit"],
                        evidence=a[i, t]["reviewed"],
                    )
                    for k, a in stages.items()
                    for t in ["state", "raw"]
                }
                ref = stages["state"][i, "state"]
                line(
                    f,
                    dict(
                        i=i,
                        split=split,
                        gold=ref["gold"],
                        valid=ref["ref"],
                        harness=pre[i]["d"] if i in pre else None,
                        candidates=cand,
                    ),
                )
            for arm, a in stages.items():
                for view in ["raw", "state"]:
                    block = [a[i, view] for i in ids]
                    key = arm + "_" + view
                    v = scores[arm][f"{desc[arm][-1]}_{split}_{view}"]
                    positive = [x for x in block if x["available"]]
                    negative = [x for x in block if x["available"] is False]
                    other = [stages["base"][i, view] for i in ids]
                    mem = scores[arm][f"{desc[arm][-1]}_{split}_memory"]
                    result[split + "_" + key] = dict(
                        n=len(block),
                        diagnosis=v["correct"],
                        macro=v["macro"],
                        recall=v["recall"],
                        invalid_labels=sum(
                            x["d"]
                            not in load(ROOT / "state_eval01/metrics.json")["labels"]
                            for x in block
                        ),
                        valid=v["valid"],
                        recovered=v["recovered"],
                        offers=v["offers"],
                        facts=v["facts"],
                        verified=v["verified"],
                        q3=mem["exact"][2],
                        memory=sum(mem["exact"]),
                        parse_memory=mem["valid"],
                        stopped=mem["stopped"],
                        verified_and_right=sum(
                            x["hit"] and x["reviewed"] for x in positive
                        ),
                        positive=len(positive),
                        negative=len(negative),
                        false_offer=sum(x["offered"] for x in negative),
                        picks=Counter(
                            x["ev"].split()[0] if x["ev"] else "invalid" for x in block
                        ),
                        compared_to_base=[
                            sum(
                                x["hit"] and not y["hit"] for x, y in zip(block, other)
                            ),
                            sum(
                                y["hit"] and not x["hit"] for x, y in zip(block, other)
                            ),
                        ],
                    )
    save(o / "results.json", result)
    for k, v in result.items():
        if k.endswith("state") or k.endswith("history_raw"):
            print(
                k,
                *(
                    v[z]
                    for z in [
                        "diagnosis",
                        "macro",
                        "valid",
                        "recovered",
                        "offers",
                        "facts",
                        "memory",
                        "parse_memory",
                        "picks",
                    ]
                ),
            )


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
