"""Read the actual selected checkpoint and its sibling. No skill is available in original LongTutor inference."""

from pathlib import Path
import sys, json, re, time
import torch
from . import engine as e, task as t
from .train import restore, weightpath
from scripts.experiments.study_cards.content_compare import generate


def deployed(p, tag, n):
    restore(p)
    inputs = e.pool("dev")[:n]
    target = e.out / tag
    target.mkdir()
    with (target / "responses.jsonl").open("x", encoding="utf8") as a:
        for off in range(0, n, 4):
            xs = inputs[off : off + 4]
            ps = [e.ids(x["public"]) for x in xs]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ys = generate(e.net, ps, e.tok, max_new_tokens=192)  # Historical readout contract.
            for x, prompt, y in zip(xs, ps, ys, strict=True):
                pred = x["public"][1]["content"].split("预测诊断：")[1].splitlines()[0]
                row = dict(
                    id=x["uid"],
                    prediction=pred,
                    prompt=prompt,
                    tokens=y,
                    content=e.tok.decode(y, skip_special_tokens=True),
                )
                print(json.dumps(row, ensure_ascii=False), file=a, flush=True)
            if (off + 4) % 20 == 0:
                print(tag, off + 4, time.ctime(), flush=True)
    e.save(
        tag + "_deploy",
        dict(
            adapter=e.sha(weightpath(p)),
            file=e.sha(target / "responses.jsonl"),
            n=n,
            greedy=True,
            limit=192,
            batch=4,
        ),
    )
    print(tag, "deployed", n, time.ctime(), flush=True)


def extra(xs):
    for x in xs:
        yield from t.views([x])
        # Keep exactly two correct. If the false row shares the subject, additionally remove the unrelated hit instead.
        if any(not y and not set(t.kc(j)) & set(t.kc(x["k"])) for j, y, s in x["h"]):
            z = dict(
                x,
                view="swap",
                h=[[j, int(j not in t.truth(x)), s] for j, y, s in x["h"]],
            )
            assert not t.truth(z) and sum(y for _, y, _ in z["h"]) == 2
            yield z
        z = dict(
            x, view="control", h=[[j, int(j in t.truth(x)), s] for j, y, s in x["h"]]
        )
        assert t.truth(x) == t.truth(z) and sum(y for _, y, _ in z["h"]) == 1
        yield z


def main():
    from functools import partial

    e.gen = partial(e.gen, bs=48)
    stage = sys.argv[2]
    cycle = e.root.parent / "cycle01"
    d = cycle / "result"
    assert e.sha(e.panel / "manifest.json") == t.read(d / "config.json")["data"]
    if stage == "read01":
        assert t.read(d / "r1_skill_audit.json")["reload"]
        for name in ["skill", "sft"]:
            deployed(d / ("r1_" + name), name, 4)
        e.report(
            list(t.views(e.pool("source1")))[:48],
            "panel_short",
            t.read(d / "r1_rule.json"),
        )
        e.save("receipt", dict(updates=0))
        return
    assert (cycle / "exitcode").read_text().strip() == "0"
    records = t.read(d / "history.json")
    last = max(r["round"] for r in records if r.get("skill", {}).get("accepted"))
    assert records[-1]["inherited_hash"] == e.sha(weightpath(d / f"r{last}_skill"))
    arms = {a: d / f"r{last}_{a}" for a in ["skill", "sft", "plain"]}
    for k, p in arms.items():
        assert e.sha(weightpath(p)) == t.read(d / (p.name + "_audit.json"))["student"]
    if stage in ("read02", "read03"):
        test = e.root.parent / "read01"
        assert (test / "exitcode").read_text().strip() == "0"
        assert t.read(test / "result/config.json")["code"]["readout.py"] == e.sha(
            Path(__file__)
        )
        name = "skill" if stage == "read02" else "sft"
        deployed(arms[name], name, 140)
    elif stage == "read04":
        xs = list(extra(e.pool("hold")))
        for tag, p in [("parent", e.start), ("retrieval", e.start), *arms.items()]:
            restore(p)
            rule = t.read(d / "r1_rule.json") if tag == "retrieval" else None
            e.report(xs, tag + "_hold", rule)
            if tag != "retrieval":
                e.report(e.pool("dev"), tag + "_transfer")
    else:
        raise ValueError(stage)
    e.save(
        "receipt",
        dict(
            updates=0,
            last=last,
            arms={k: e.sha(weightpath(p)) for k, p in arms.items()},
        ),
    )


if __name__ == "__main__":
    e.init(sys.argv[1])
    main()
