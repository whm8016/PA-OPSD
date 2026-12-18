"""Only the current student work is visible. Keys for evaluation stay on the local machine."""

from pathlib import Path
import sys, time
import torch
from . import run as r
from .task import prompt
from scripts.experiments.tutor_loop import engine as e
from scripts.experiments.tutor_loop.train import restore, weightpath


def first(z):
    return [
        dict(role="system", content="你是小学数学导师，需判断学生当前这一步能否成立。"),
        dict(
            role="user",
            content=f"题目：{z['q']}\n学生第一步：{z['step']}\n判断这一步是否合理。若理解、列式或计算有错回答“错”，若这一步成立回答“对”。只答一个字。",
        ),
    ]


@torch.no_grad()
def read(xs, name, bs=48, raw_test=False):
    ps = [e.ids(first(x)) for x in xs]
    assert all(set(x) == {"id", "q", "step"} for x in xs)
    uniq = sorted(set(map(tuple, ps)), key=lambda x: (len(x), x))
    cache = {}
    for i in range(0, len(uniq), bs):
        b = uniq[i : i + bs]
        z, y, m = r.forward(b)
        cache.update(zip(b, zip(z.tolist(), y.tolist(), m.exp().tolist())))
    if raw_test:
        yy = e.gen([list(z) for z in uniq[:8]], 1, bs=8)
        e.save("greedy_probe", yy)
    e.save(
        name,
        [
            dict(
                id=x["id"],
                tokens=p,
                logit=cache[tuple(p)][0],
                raw=cache[tuple(p)][1],
                mass=cache[tuple(p)][2],
            )
            for x, p in zip(xs, ps, strict=True)
        ],
    )
    print(name, len(ps), len(uniq), time.ctime(), flush=True)


def evaluate(tag, w, short):
    restore(w)
    print("load", tag, e.sha(weightpath(w)), flush=True)
    for task in ["xes", "test", "svamp", "step"]:
        xs = e.pool(task)
        if short:
            xs = xs[:48]
        if task == "step":
            read(xs, tag + "_step", raw_test=short)
        else:
            for blind in [True, False]:
                r.evaluate(
                    xs, tag + "_" + task + ("_mask" if blind else ""), blind, bs=48
                )
    e.save(tag + "_done", dict(sha=e.sha(weightpath(w)), complete=True))


if __name__ == "__main__":
    r.init()
    stage = sys.argv[2]
    if stage == "eval01":
        evaluate("probe", r.parent, True)
        e.save("receipt", dict(ok=True))
    else:
        pre = e.root.parent / "eval01"
        assert (pre / "exitcode").read_text().strip() == "0"
        assert (
            e.sha(Path(__file__))
            == e.t.read(pre / "result/binding.json")["code"]["readout.py"]
        )
        assert (
            e.sha(e.panel / "manifest.json")
            == e.t.read(pre / "result/config.json")["data"]
        )
        seed = int(stage[4:])
        base = e.root.parent / f"cycle{seed}"
        receipt = e.t.read(base / "result/receipt.json")
        assert receipt["verified"] and receipt["seed"] == seed
        assert (base / "exitcode").read_text().strip() == "0"
        paths = {}
        if seed == 42:
            paths["start"] = r.parent
        for k, v in receipt["models"].items():
            w = base / v["next"]
            assert e.sha(weightpath(w)) == v["sha"]
            paths[k] = w
        control = e.root.parent / f"open{seed}"
        assert (control / "exitcode").read_text().strip() == "0"
        for k, v in e.t.read(control / "result/receipt.json")["models"].items():
            p = Path(v["path"])
            assert e.sha(weightpath(p)) == v["sha"]
            paths["open_" + k] = p
        done = {}
        for tag, w in paths.items():
            if w not in done:
                evaluate(tag, w, False)
                done[w] = tag
        e.save(
            "receipt", dict(alias={k: done[w] for k, w in paths.items()}, verified=True)
        )
