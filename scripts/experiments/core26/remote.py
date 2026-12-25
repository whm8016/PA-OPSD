"""Adapt main24.run transport and the same silent-launch audit to the new manifest."""
import ctypes
import inspect
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from ..study_cards.math_teacher.ship import launch as queued
from ..dk_teacher128.remote import connect, parent
from ..skill_evolution import transfer
from ..opd_evolution_research.adaptive.bridge import frozen
from . import S as HERE, PORT, GPU as UUID, R, dump, hidden, read, rows, sha
from ..main24 import now
from .plan import verify as verify_plan


def session():
    hidden()
    verify_plan()
    assert "CREATE_NO_WINDOW" in inspect.getsource(transfer.call)
    assert all(flag in inspect.getsource(queued) for flag in (
        "AUTO_POWEROFF=0", "flock -w 14400 8", "flock -w 120 7", "flock -n 9",
    ))
    ctl = connect(R, PORT, UUID)
    assert ctl.ship.WHERE == "opsd-bupt/runs/adaptive_" + R.name
    assert ctl.ship.launch is not queued
    return ctl


def status(ctl):
    s = ctl.ship
    info = s.ssh(s.identity() + "date -Is; nvidia-smi --query-gpu=uuid,name,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits; "
                 "nvidia-smi --query-compute-apps=pid --format=csv,noheader; "
                 'for pid in $(ps -u "$(whoami)" -o pid=,comm= | awk \'$2~/python|flock|timeout|nohup/ {print $1}\'); do '
                 'dir=$(readlink "/proc/$pid/cwd" || true); case "$dir" in "$HOME"/opsd-bupt/runs/*) echo "$pid ${dir##*/runs/}";; esac; done')
    assert UUID in info
    return dict(time=now(), info=info, queue=ctl.queue())


def check(tag):
    dest = R/tag
    dest.mkdir()
    calls = []
    original = subprocess.run

    def observe(cmd, *args, **kw):
        name = Path(cmd[0]).stem.lower() if isinstance(cmd, (tuple,list)) else ""
        trace = name in ("ssh", "scp")
        if trace:
            assert kw["creationflags"] & subprocess.CREATE_NO_WINDOW
            assert not ctypes.windll.kernel32.GetConsoleWindow()
        done = original(cmd, *args, **kw)
        if trace:
            calls.append(dict(program=name, flags=kw["creationflags"], exit=done.returncode))
        return done

    with patch.object(subprocess, "run", observe):
        ctl = session()
        info = status(ctl)
    assert {c["program"] for c in calls} == {"ssh","scp"} and all(c["exit"] == 0 for c in calls)
    access = rows(R/"access.jsonl")[-1]
    assert access["port"] == PORT and access["uuid"] == UUID and access["roundtrip"]
    assert sha(R/"echo0.json") == sha(R/"plan.json")
    dump(dest/"verified.json", dict(
        **info, calls=calls, port=PORT, uuid=UUID, console=False, base=frozen()["base"],
        plan=sha(R/"plan.json"), start=sha(HERE/"start.py"), transport=sha(transfer.__file__),
        queue_code=sha(inspect.getsourcefile(queued)), gpu_steps=0, api=0,
    ))
    print("checked", info, calls, flush=True)


def dispatch(op, *names):
    hidden()
    assert names and all(re.fullmatch(r"[a-z0-9_]+", x) for x in names)
    if op == "check":
        check(*names)
        return
    valid = read(R / "access01/verified.json")
    assert valid["plan"] == sha(R/"plan.json") and valid["start"] == sha(HERE/"start.py")
    assert valid["transport"] == sha(transfer.__file__) and valid["queue_code"] == sha(inspect.getsourcefile(queued))
    # Capture the unmodified wait_card launcher before connect installs the immediate lock.
    from . import execute
    assert execute.queued is queued
    ctl = session()
    if op == "status":
        dest = R/names[0]
        dest.mkdir()
        report = status(ctl)
        dump(dest/"status.json", report)
        print(report)
    else:
        execute.main(ctl, op, names)


if __name__ == "__main__":
    dispatch(*sys.argv[1:])
