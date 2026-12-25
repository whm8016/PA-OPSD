"""Hidden local controller. Strict host-key verification is retained for every child."""

import datetime
import os
import re
import subprocess
import sys

from .panel import RUN, dump


def main():
    mode, name, *flags = sys.argv[1:]
    if (
        mode not in ("probe", "run", "forward", "screen", "learn", "evolve", "induce")
        or not re.fullmatch(r"[a-z0-9_]+", name)
        or os.name != "nt"
    ):
        raise RuntimeError("Use a prepared run and a supported stage on Windows")
    root = RUN / name
    prefix = root / ("launch_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    cmd = [
        sys.executable,
        "-B",
        "-u",
        "-X",
        "utf8",
        "-m",
        __package__ + ".mine" if mode == "induce" else __package__,
        mode,
        name,
        *flags,
    ]
    with prefix.with_suffix(".log").open("xb") as out:
        child = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
            env=dict(os.environ, PYTHONHASHSEED="0"),
        )
    dump(prefix.with_suffix(".json"), dict(mode=mode, pid=child.pid, console=False))
    print(child.pid, prefix.with_suffix(".log"))


if __name__ == "__main__":
    main()
