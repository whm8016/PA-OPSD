import sys, subprocess, os, datetime
from . import R, dump, plan

if __name__ == "__main__":
    R.mkdir(exist_ok=True)
    if not (R / "plan.json").exists():
        dump(R / "plan.json", plan())
    mod, *args = sys.argv[1:]
    assert mod in ("run", "score", "idle", "retry")
    log = R / (datetime.datetime.now().strftime("%H%M%S_%f") + "_" + mod + ".log")
    with log.open("xb") as stream:
        p = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-u",
                "-X",
                "utf8",
                "-m",
                __package__ + "." + mod,
                *args,
            ],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
            env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"},
        )
    dump(log.with_suffix(".json"), dict(pid=p.pid, mod=mod, args=args))
    print(p.pid, log)
