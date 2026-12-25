"""Hidden Windows launcher. Logs and invocations are append-only."""
import os
import subprocess
import sys
from datetime import datetime

from . import R, dump


def main(op, *names):
    assert op in ("check", "run", "status", "finish", "probe", "fast", "readout")
    stamp = datetime.now().strftime("%H%M%S_%f") + "_" + op
    log = R / (stamp + ".log")
    with log.open("xb") as handle:
        proc = subprocess.Popen(
            [sys.executable, "-B", "-u", "-X", "utf8", "-m", __package__ + ".run", op, *names],
            stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONHASHSEED":"0", "PYTHONUTF8":"1"},
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    dump(log.with_suffix(".start.json"), dict(pid=proc.pid, op=op, args=names, log=str(log)))
    print(proc.pid, log)


if __name__ == "__main__":
    main(*sys.argv[1:])
