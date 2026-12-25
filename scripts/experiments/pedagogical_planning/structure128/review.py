"""Orthogonal mechanism checks. Only exact, terminated first lines are accepted."""

import sys, shutil, traceback
from collections import Counter
from .build import ROOT, load, save, sha, rows, Tokenizer, TOK


def report(out, tag):
    d = ROOT / tag
    r = d / "result"
    p = d / "payload"
    assert (d / "status").read_text() == "complete" and load(d / "returned.json")[
        "exit"
    ] == 0
    pin = load(p / "config.json")
    for f, h in pin["files"].items():
        assert sha(p / f) == h
    for f, h in load(d / "returned.json")["files"].items():
        assert sha(d / f) == h
    update = load(r / "update.json")
    reload = load(r / "reload.json")
    assert (
        update["base_unchanged"]
        and update["delta"] > 0
        and update["final"] == reload["reloaded"]
        and reload["effective_delta"] > 0
    )
    train = load(p / "train.json")
    test = load(p / "test.json")
    loss = list(rows(r / "loss.jsonl"))
    steps = list(rows(r / "steps.jsonl"))
    assert len(steps) == update["steps"] == len(train) // 4 and steps[-1][
        "rows"
    ] == len(train)
    assert all(0 < z["grad"] and z["lr"] == pin["lr"] for z in steps)
    cold = load(r / "start.json")["initial"]
    assert update["initial"] == (pin["resume"] or cold)
    tok = Tokenizer.from_file(str(TOK))
    spans = {}
    for v, z in zip(train, loss, strict=True):
        task = v["task"]
        assert (
            v["i"] == z["i"]
            and z["task"] == task
            and z["length"] == len(v["prompt"])
            and z["nt"] == len(v["tokens"]) == len(v["mask"])
        )
        assert (
            abs(sum(z["loss"][k] * v["weights"][k] for k in v["fields"]) - z["total"])
            < 1e-4
        )
        assert (
            v["prompt"][-1] == 198
            and v["tokens"][-1] == 151645
            and v["fields"][v["mask"][-1]] == "format"
        )
        if task not in spans:
            spans[task] = [
                [
                    len(v["prompt"]) - 1 + k,
                    v["fields"][m],
                    t,
                    tok.decode([t], skip_special_tokens=False),
                ]
                for k, (m, t) in enumerate(zip(v["mask"], v["tokens"]))
            ]
    save(out / "positions.json", spans)
    data = dict(
        steps=len(steps),
        initial=cold,
        update=update,
        effective=reload["effective_delta"],
        peak=max(s["peak"] for s in steps),
    )
    if pin["short"]:
        g = list(rows(r / "grads.jsonl"))
        direct = list(rows(r / "direct.jsonl"))
        assert {v["field"] for v in g if v["lora_grad"] > 0} >= {
            "kind",
            "shared",
            "delta",
            "choice",
            "outcome",
            "diagnosis",
        }
        assert (
            len(direct) == 1
            and min(direct[0]["grad"].values()) > 0
            and set(direct[0]["grad"]) == set(train[-1]["fields"])
        )
        data.update(short=g, official=direct)
    ans = {(v["i"], v["task"]): v for v in load(ROOT / "data01/answers.json")}
    preds = list(rows(r / "outputs.jsonl")) if test else []
    rank = (
        {(v["step"], v["i"], v["task"]): v["scores"] for v in rows(r / "rank.jsonl")}
        if (r / "rank.jsonl").exists()
        else {}
    )
    assert not rank or len(rank) == len(preds)
    assert len(preds) == (1 + int(pin["before"])) * len(test)
    for step in sorted({p["step"] for p in preds}):
        pred = [v for v in preds if v["step"] == step]
        info = []
        for v, t in zip(pred, test, strict=True):
            k = (v["i"], v["task"])
            a = ans[k]
            assert k == (t["i"], t["task"])
            lines = v["text"].strip().splitlines() if v["ended"] else []
            choice = lines[0].strip() if lines else ""
            hit = choice == a["target"]
            scores = rank.get((step, *k), {})
            pick = max(scores, key=scores.get) if scores else None
            outcome = hit and len(lines) >= 2 and lines[1].strip() == a.get("outcome")
            info.append(
                dict(
                    **a,
                    text=v["text"],
                    ended=v["ended"],
                    choice=choice,
                    scores=scores,
                    pick=pick,
                    ranked=pick == a["target"],
                    hit=hit,
                    joint=outcome,
                )
            )
        save(out / f"step{step}.json", info)
        for fresh in [False, True]:
            rel = [
                v for v in info if v["task"] == "relation" and (not fresh or v["fresh"])
            ]
            both = {
                v["i"]: [u for u in info if u["i"] == v["i"]]
                for v in info
                if v["task"] == "choose0" and (not fresh or v["fresh"])
            }
            data[f"{step}_{fresh}"] = dict(
                finished=sum(v["ended"] for v in info),
                relation=len(rel),
                hits=sum(v["hit"] for v in rel),
                ranked=sum(v["ranked"] for v in rel) if rank else None,
                ranked_confusion=Counter(v["target"] + "->" + v["pick"] for v in rel)
                if rank
                else None,
                ranked_both=sum(all(u["ranked"] for u in vs) for vs in both.values())
                if rank
                else None,
                confusion=Counter(v["target"] + "->" + v["choice"][:5] for v in rel),
                pairs=len(both),
                both=sum(all(u["hit"] for u in vs) for vs in both.values()),
                both_result=sum(all(u["joint"] for u in vs) for vs in both.values()),
            )
    save(out / "review.json", data)
    print(data)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        report(out, sys.argv[2])
    except Exception:
        (out / "failed.txt").write_text(traceback.format_exc(), "utf8")
        raise
