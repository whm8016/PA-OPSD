"""Refresh a counterexample bank from the current tutor's mistakes."""

from pathlib import Path
from scripts.experiments.tutor_loop import engine as e
from scripts.experiments.tutor_loop.train import restore, weightpath
from .training import draw, four, pick, update, scores


def run(r, stage):
    test = e.root.parent / "smoke01"
    assert (test / "exitcode").read_text().strip() == "0"
    assert e.t.read(test / "result/receipt.json")["ok"]
    for f in ["training.py", "task.py", "run.py"]:
        assert (
            e.sha(Path(__file__).parent / f)
            == e.t.read(test / "result/binding.json")["code"][f]
        )
    seed = int(stage[5:])
    assert seed in [42, 314, 2718]
    arms = ["adaptive", "frozen", "uniform"]
    parents = {a: r.parent for a in arms}
    history = []
    for i in [1, 2, 3]:
        prefix = "g" + str(i) + "_"
        rnd = seed + 100 * i
        pairs = draw(e.pool("round" + str(i)), rnd)
        gate = four(draw(e.pool("gate" + str(i)), 999 + i))
        e.save(prefix + "pool", [(x["uid"], w) for x, w in pairs])
        restore(r.parent, True)
        old = r.evaluate(four(pairs), prefix + "fixed_pool").reshape(-1, 4)
        if i > 1:
            restore(parents["adaptive"], True)
            now = r.evaluate(four(pairs), prefix + "online_pool").reshape(-1, 4)
        else:
            now = old
        selected = {
            a: pick(pairs, now if a == "adaptive" else old, a, 24, rnd) for a in arms
        }
        bank = {
            arm: dict(
                indices=idx,
                estimated=scores((now if arm == "adaptive" else old)[idx]),
                examples=[(pairs[j][0]["uid"], pairs[j][1]) for j in idx],
            )
            for arm, idx in selected.items()
        }
        bank["overlap"] = len(set(selected["adaptive"]) & set(selected["frozen"]))
        e.save(prefix + "bank", bank)
        print(prefix, "overlap", bank["overlap"], flush=True)
        previous = parents.copy()
        log = {}
        for a in arms:
            if i == 1 and a == "frozen":
                assert selected["frozen"] == selected["adaptive"]
                parents[a] = parents["adaptive"]
                log[a] = dict(log["adaptive"], shared=True)
                continue
            tag = prefix + a
            r.torch.manual_seed(seed + i)
            data = four([pairs[j] for j in selected[a]])
            current = previous[a]
            restore(current, True)
            before = r.evaluate(gate, tag + "_before").reshape(-1, 4)
            dest = update(r, tag, current, data)
            after = r.evaluate(gate, tag + "_after").reshape(-1, 4)
            initial = scores(before)
            final = scores(after)
            keep = (
                final["all"] >= initial["all"]
                and final["fields"][0] >= initial["fields"][0] - 2
                and final["fields"][2] >= initial["fields"][2] - 2
            )
            if keep:
                parents[a] = dest
            log[a] = dict(
                before=initial,
                after=final,
                keep=keep,
                candidate=str(dest),
                next=str(parents[a]),
                previous=str(current),
                sha=e.sha(weightpath(parents[a])),
            )
            print(tag, initial, final, keep, flush=True)
        history.append(log)
        e.save(prefix + "gate", log)
    e.save("history", history)
    e.save("receipt", dict(seed=seed, models=history[-1], verified=True))
