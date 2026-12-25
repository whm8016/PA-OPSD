"""Hidden Windows launch with checksummed transport, one short batch per adapter, then full dev."""

import sys, shutil, zipfile, ctypes, subprocess, re
from unittest.mock import patch
from pathlib import Path
from . import R, S, EOS, BATCH, plan, sha, read, rows, dump, lines, hidden
from ..core26 import GPU, PORT
from ..core26.remote import status
from ..dk_teacher128.remote import connect
from ..study_cards.math_teacher.ship import launch as queued


def access():
    hidden()
    assert read(R / "plan.json") == plan()
    old = subprocess.run
    calls = []

    def verify(cmd, *args, **kw):
        name = Path(cmd[0]).stem.lower()
        if name in ("ssh", "scp"):
            assert (
                kw["creationflags"] & subprocess.CREATE_NO_WINDOW
                and not ctypes.windll.kernel32.GetConsoleWindow()
            )
            calls.append(name)
        return old(cmd, *args, **kw)

    with patch.object(subprocess, "run", verify):
        ctl = connect(R, PORT, GPU)
        info = status(ctl)
    assert set(calls) == {"ssh", "scp"}
    print(info, calls)
    return ctl


def prepare(job, n):
    cfg = read(R / "plan.json")
    p = job / "payload"
    p.mkdir(parents=True)
    shutil.copyfile(S / "gpu.py", p / "gpu.py")
    source = Path(cfg["groups"]["M2u"]["old"]).parents[1] / "payload/code.zip"
    assert (
        sha(source)
        == "96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e"
    )
    changes = {
        "scripts/experiments/study_cards/" + a
        for a in ("content_compare.py", "bridge_opd.py", "plan_a/train.py")
    }
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(p / "code.zip", "x") as out:
        assert changes.issubset(src.namelist())
        for name in src.namelist():
            out.writestr(
                name, Path(name).read_bytes() if name in changes else src.read(name)
            )
    ids = None
    for arm, m in cfg["groups"].items():
        xs = rows(m["old"])
        assert len(xs) == len({x["id"] for x in xs}) == 140
        if ids is None:
            ids = [x["id"] for x in xs]
        assert ids == [x["id"] for x in xs] and all(
            len(x["prompt"]) + 512 <= 32768 for x in xs
        )
        assert sha(Path(m["old"]).parents[1] / "payload/code.zip") == sha(source)
        count = BATCH[arm] if n == 4 else n
        lines(
            p / (arm + ".jsonl"),
            [
                dict(id=x["id"], prompt=x["prompt"], prediction=x["prediction"])
                for x in xs[:count]
            ],
        )
    dump(p / "bind.json", dict(**cfg, n=n, files={x.name: sha(x) for x in p.iterdir()}))
    return p


def verify(job, n):
    p = job / "payload"
    b = read(p / "bind.json")
    done = read(job / "result/done.json")
    assert (
        done["bind"] == sha(p / "bind.json")
        and done["updates"] == 0
        and done["frozen"]
        and done["limit"] == 512
    )
    assert all(sha(p / x) == h for x, h in b["files"].items())
    ret = read(job / "returned.json")
    assert ret["exit"] == 0 and all(sha(job / x) == h for x, h in ret["files"].items())
    report = {}
    for arm, m in b["groups"].items():
        count = BATCH[arm] if n == 4 else n
        xs = rows(m["old"])[:count]
        ys = rows(job / "result" / (arm + ".jsonl"))
        assert len(xs) == len(ys) == count
        mismatch = []
        for i, (x, y) in enumerate(zip(xs, ys, strict=True), 1):
            assert all(x[k] == y[k] for k in ("prompt", "prediction", "id"))
            t = y["tokens"]
            assert len(t) <= 512 and (t[-1] in EOS or len(t) == 512)
            assert (t[-1] in EOS) == (y["finish"] == "eos")
            if x["tokens"] != t[:192]:
                mismatch.append(i)
        report[arm] = dict(
            n=count,
            drift=mismatch,
            old_cap=sum(x["tokens"][-1] not in EOS for x in xs),
            new_cap=sum(x["finish"] == "length" for x in ys),
            changed=sum(x["content"] != y["content"] for x, y in zip(xs, ys)),
            mean=sum(len(y["tokens"]) for y in ys) / count,
            max=max(len(y["tokens"]) for y in ys),
        )
    if not (job / "verified.json").exists():
        dump(job / "verified.json", report)
    print(report)
    if n == 4:
        assert all(not r["drift"] for r in report.values()), "inspect prefix"


def run(short, full):
    assert all(re.fullmatch("[a-z0-9_]+", s) for s in (short, full))
    ctl = access()
    s = ctl.ship
    for tag, n in [(short, 4), (full, 140)]:
        job = R / tag
        dest = s.WHERE + "/" + tag
        if not (job / "launched.json").exists():
            p = prepare(job, n)
            dump(job / "device.json", status(ctl))
            assert (
                queued(job, p, f"{s.PY} -B -u gpu.py {s.MODEL}", 10800, wait_card=GPU)
                == dest
            )
        assert read(job / "launched.json")["remote"] == dest
        print("launched", tag)
        if not (job / "returned.json").exists():
            s.collect(job, dest, 25500)
        verify(job, n)
    print(status(ctl))


if __name__ == "__main__":
    run(*sys.argv[1:])
