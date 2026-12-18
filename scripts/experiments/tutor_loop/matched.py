"""Supplementary hard-label distillation. Freeze the exact same privileged teacher, greedy targets up to 24 tokens."""

import sys, time
from functools import partial
from . import engine as e, task as t
from .train import fit, restore, weightpath
from .readout import extra
from .loop import examples


def main():
    e.init(sys.argv[1])
    smoke = sys.argv[2] == "demo01"
    d = e.root.parent / "cycle01/result"
    assert t.read(d / "history.json")[-1]["inherited_hash"] == e.sha(
        weightpath(d / "r1_skill")
    )
    assert t.read(d / "config.json")["data"] == e.sha(e.panel / "manifest.json")
    if not smoke:
        prev = e.root.parent / "demo01"
        assert (prev / "exitcode").read_text().strip() == "0"
        old = t.read(prev / "result/config.json")
        assert all(
            e.sha(e.root / "scripts/experiments/tutor_loop" / f) == old["code"][f]
            for f in (
                "task.py",
                "engine.py",
                "matched.py",
                "train.py",
                "loop.py",
                "readout.py",
            )
        )
        assert t.read(prev / "result/receipt.json")["ok"]
    xs = examples(1)
    rule = t.read(d / "r1_rule.json")
    if smoke:
        xs = xs[:4]
    old = t.read(d / "r1_skill_roll.json")[: len(xs)]
    restore(e.start, True)
    ps = [e.ids(t.teach(x, rule)) for x in xs]
    for x, p, y in zip(xs, ps, old, strict=True):
        assert (x["uid"], x["view"], p, e.ids(t.public(x))) == (
            y["uid"],
            y["view"],
            y["teacher"],
            y["p"],
        )
    seqs = e.gen(ps, 24, bs=4)
    assert all(0 < len(s) <= 24 for s in seqs)
    e.save(
        "targets",
        [
            dict(uid=x["uid"], view=x["view"], teacher=p, tokens=s)
            for x, p, s in zip(xs, ps, seqs, strict=True)
        ],
    )
    dest = fit("demo", e.start, xs, rule, "sft", demonstrations=seqs)
    if smoke:
        e.report(xs, "check")
    else:
        e.gen = partial(e.gen, bs=48)
        e.report(list(extra(e.pool("hold"))), "demo_hold")
        e.report(e.pool("dev"), "demo_transfer")
    e.save("receipt", dict(ok=True, sha=e.sha(weightpath(dest)), n=len(xs)))


if __name__ == "__main__":
    main()
