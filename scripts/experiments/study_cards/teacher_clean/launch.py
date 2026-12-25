from pathlib import Path
import sys, os, subprocess as sp, re

root = Path("outputs/pa_opsd/teacher_clean_20261219_r1")
task, tag, *args = sys.argv[1:]
assert task in ("access", "grade", "snapshot") and re.fullmatch("[a-z0-9_]+", tag)
with (root / (tag + ".log")).open("xb") as file:
    proc = sp.Popen(
        [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-B",
            "-m",
            __package__ + "." + task,
            tag,
            *args,
        ],
        env=dict(os.environ, PYTHONHASHSEED="0"),
        stdin=sp.DEVNULL,
        stdout=file,
        stderr=sp.STDOUT,
        creationflags=sp.CREATE_NO_WINDOW,
    )
    print(proc.pid)
