"""Local stage runner. Keep input contracts, exact code, failures and logs."""

import contextlib
import datetime as dt
import re
import shutil
import sys
import traceback

from . import OUT, PLAN, SRC, dump, sha


def main():
    cmd, tag, *args = sys.argv[1:]
    assert __debug__ and re.fullmatch("[a-z][a-z0-9_]+", tag)
    out = OUT / tag
    out.mkdir()
    code = out / "code"
    code.mkdir()
    for p in SRC.glob("*.py"):
        shutil.copyfile(p, code / p.name)
    shutil.copyfile(PLAN, code / PLAN.name)
    clock = lambda: dt.datetime.now().astimezone().isoformat()
    dump(
        out / "config.json",
        {
            "start": clock(),
            "cmd": cmd,
            "args": args,
            "plan": sha(PLAN),
            "version": sys.version,
            "code": {p.name: sha(p) for p in code.iterdir()},
            "api": 0,
            "model_runs": 0,
        },
    )
    ok = False
    try:
        with (
            (out / "run.log").open("x", encoding="utf8") as f,
            contextlib.redirect_stdout(f),
            contextlib.redirect_stderr(f),
        ):
            try:
                if cmd == "audit":
                    from .audit import run
                elif cmd == "adjacent":
                    from .adjacent import run
                elif cmd == "supervision":
                    from .supervision import run
                elif cmd == "replay":
                    from .replay import run
                elif cmd == "coverage":
                    from .replay import coverage as run
                elif cmd == "view":
                    from .view import run
                elif cmd in ("deck", "rate", "compare"):
                    from .review import compare, deck, rate

                    run = {"deck": deck, "rate": rate, "compare": compare}[cmd]
                else:
                    raise ValueError(cmd)
                run(out, *args)
                ok = True
            except BaseException:
                traceback.print_exc()
                raise
    finally:
        dump(
            out / "status.json",
            {
                "status": "done" if ok else "failed",
                "end": clock(),
                "api": 0,
                "steps": 0,
                "files": {
                    p.relative_to(out).as_posix(): sha(p)
                    for p in out.rglob("*")
                    if p.is_file()
                },
            },
        )
        print(out, "done" if ok else "failed")
        print((out / "run.log").read_text("utf8")[-1100:])


if __name__ == "__main__":
    main()
