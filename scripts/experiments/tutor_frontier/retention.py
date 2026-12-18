"""Same deployment inputs and same decoder as the earlier 140-card transfer readout."""
from pathlib import Path
import sys
from . import run as r
from scripts.experiments.tutor_loop import engine as e
from scripts.experiments.tutor_loop.train import restore, weightpath


def bridge(key, short=False):
    rows = e.pool("bridge")
    assert len(rows) == 192 and all(set(x)=={"id","q","goal","a","b","sym","rhs"} for x in rows)
    for mask in [False,True]:
        r.evaluate(rows[:16] if short else rows, key+"_bridge"+("_mask" if mask else ""),mask,bs=48)


def main():
    from functools import partial
    r.init()
    e.gen = partial(e.gen,bs=48)
    sample = e.pool("dev")
    assert len(sample) == len({x["uid"] for x in sample}) == 140
    stage = sys.argv[2]
    if stage == "retain03":
        n = sorted(range(140), key=lambda i: len(e.ids(e.t.public(sample[i]))))[:48]
        e.report([sample[i] for i in n], "probe")
        bridge("probe",True)
        e.save("receipt", dict(updates=0, indices=n))
        return
    assert stage == "retain04"
    short = e.root.parent / "retain03"
    assert (short / "exitcode").read_text().strip() == "0"
    assert e.t.read(short / "result/binding.json")["code"]["retention.py"] == e.sha(Path(__file__))
    conf = e.t.read(short / "result/config.json")
    assert conf["data"] == e.sha(e.panel / "manifest.json")
    names = {}
    paths = {}
    bridge("start")
    for seed in [42, 314, 2718]:
        base = e.root.parent / f"cycle{seed}"
        assert (base / "exitcode").read_text().strip() == "0"
        m = e.t.read(base / "result/receipt.json")
        assert m["seed"] == seed and m["verified"]
        for arm, v in m["models"].items():
            key = f"s{seed}_{arm}"
            file = base / v["next"]
            digest = e.sha(weightpath(file))
            assert digest == v["sha"]
            if digest not in paths:
                restore(file)
                e.report(sample, key)
                bridge(key)
                paths[digest] = key
            names[key] = dict(sha=digest, source=paths[digest])
    e.save("receipt", dict(updates=0, models=names))


if __name__ == "__main__":
    main()
