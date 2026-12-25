"""Hidden BUPT execution. No new experiment starts without verified short updates."""

import shutil
import sys
import time

from ..dk_teacher128.remote import connect, parent
from . import (
    ARMS,
    CFG,
    DEVICES,
    PIN,
    PRE,
    PRIOR,
    SRC,
    START,
    TEACHER,
    R,
    dump,
    hidden,
    load,
    read,
    sha,
)


def run(ctl, tag, arm, short):
    assert arm in ARMS and tag.startswith(("smoke_" if short else "") + arm)
    job = R / tag
    s = ctl.ship
    load()
    policy = read(R / "protocol02.json")
    assert (
        sha(R / "protocol02.json")
        == "21be958f94886d54b43a6bec9c2c7616fb76660da90e7e1dc430809238788711"
    )
    det = tag in policy["smoke"][arm] if short else tag == policy["formal"][arm]
    assert det or (job / "launched.json").exists()
    if det:
        assert policy["plan"] == sha(R / "plan.json") and policy["source"] == sha(
            SRC / "deterministic.py"
        )
    if not short:
        gate = read(R / ("det_pair.json" if det else "smoke_pair.json"))
        assert gate["matched"]
        for x in ARMS:
            f = R / gate["tags"][x]
            assert sha(f / "verified.json") == gate["sha"][x]
            if det:
                assert gate["repeated"][x] == sha(
                    R / policy["smoke"][x][1] / "verified.json"
                )
    cmd = (
        'flock -n -E 96 "$HOME/opsd-bupt/experiment-'
        + DEVICES[21592]
        + '.lock" '
        + s.PY
        + (" -B -u deterministic.py " if det else " -B -u gpu.py ")
        + s.MODEL
        + " "
        + parent
        + " "
        + ctl.adapter
    )
    if not (job / "launched.json").exists():
        assert not job.exists()
        while ctl.queue():
            print("queue busy", time.time(), flush=True)
            time.sleep(25)
        p = job / "payload"
        p.mkdir(parents=True)
        for f in [PRE / "code.zip", PRIOR / "learn.py"]:
            assert sha(f) == PIN[f]
        assert sha(SRC / "gpu.py") == read(R / "plan.json")["gpu"]
        for f in [
            PRE / "code.zip",
            PRIOR / "learn.py",
            SRC / "gpu.py",
            R / "dev.jsonl",
        ]:
            shutil.copyfile(f, p / f.name)
        if det:
            shutil.copyfile(SRC / "deterministic.py", p / "deterministic.py")
        shutil.copyfile(R / (arm + ".jsonl"), p / "fit.jsonl")
        dump(
            p / "bind.json",
            dict(
                arm=arm,
                deterministic=det,
                protocol=sha(R / "protocol02.json"),
                smoke=short,
                sha={f.name: sha(f) for f in p.iterdir()},
                start=START,
                config=CFG,
                teacher=TEACHER,
                plan=sha(R / "plan.json"),
            ),
        )
        s.launch(job, p, cmd, 7200)
    launch = read(job / "launched.json")
    assert launch["remote"] == s.WHERE + "/" + tag and launch["command"] == cmd
    assert sha(job / "send.tgz") == launch["sha"]
    if not (job / "returned.json").exists():
        s.collect(job, launch["remote"], 7200)
    assert read(job / "returned.json")["exit"] == 0
    from .checks import verify

    verify(job, arm, short)
    print("verified", tag, flush=True)


if __name__ == "__main__":
    hidden()
    ctl = connect(R)
    for code in sys.argv[1:]:
        if code == "det_gate":
            from .checks import repeat

            repeat()
            continue
        if code == "finish":
            from .checks import pair

            pair("a02", "b02", False)
            continue
        name, arm, mode = code.split(":")
        if mode == "gate":
            from .checks import pair

            deadline = time.monotonic() + 400
            while not all((R / tag / "verified.json").exists() for tag in (name, arm)):
                if time.monotonic() > deadline:
                    raise TimeoutError("two completed short updates are required")
                time.sleep(5)
            pair(name, arm, True)
            continue
        assert mode in ("short", "formal")
        run(ctl, name, arm, mode == "short")
