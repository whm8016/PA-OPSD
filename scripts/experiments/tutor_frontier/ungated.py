"""Supplemental: continue every update, including those previously rejected. Reuse common prefixes."""

from . import run as r
from .training import draw, four, pick, update, scores
from scripts.experiments.tutor_loop.train import restore, weightpath
from scripts.experiments.tutor_loop import engine as e
import torch, sys


def main():
    r.init()
    seed = int(sys.argv[2][len("open") :])
    other = e.root.parent / f"cycle{seed}"
    assert (other / "exitcode").read_text().strip() == "0"
    bind = e.t.read(other / "result/binding.json")
    for f in ["training.py", "run.py", "task.py"]:
        assert bind["code"][f] == e.sha(
            e.root / "scripts/experiments/tutor_frontier" / f
        )
    hist = e.t.read(other / "result/history.json")
    paths = {}
    events = {}
    for arm in ["uniform", "frozen", "adaptive"]:
        start = r.parent
        for i, log in enumerate(hist, 1):
            tag = f"g{i}_{arm}"
            old = log[arm]
            original = other / old["candidate"]
            m = e.t.read(other / "result" / (original.name + "_update.json"))
            if m["parent"] == e.sha(weightpath(start)):
                assert e.sha(weightpath(original)) == m["student"]
                start = original
                events[tag] = dict(reused=True, path=str(start))
                continue
            pairs = draw(e.pool(f"round{i}"), seed + 100 * i)
            if arm == "adaptive":
                restore(start, True)
                logits = r.evaluate(four(pairs), tag + "_pool").reshape(-1, 4)
                indices = pick(pairs, logits, arm, 24, seed + 100 * i)
            else:
                indices = e.t.read(other / "result" / f"g{i}_bank.json")[arm]["indices"]
            examples = four([pairs[j] for j in indices])
            torch.manual_seed(seed + i)
            start = update(r, tag, start, examples).resolve()
            events[tag] = dict(reused=False, path=str(start), indices=indices)
        paths[arm] = dict(path=str(start), sha=e.sha(weightpath(start)))
    e.save("receipt", dict(models=paths, events=events, verified=True))


if __name__ == "__main__":
    main()
