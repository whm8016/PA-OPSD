"""Local-only readout from immutable training CE targets. Runs append-only stages."""

import contextlib
import datetime as dt
import re
import shutil
import sys
import traceback
from pathlib import Path

from ..dk_teacher128 import PANEL, O, dump, read, rows, sha
from ..dk_teacher128 import R as OLD
from ..opd_evolution_research import TOK

SRC = Path(__file__).parent
OUT = O / "tutor_target20_20261220_r1"
JOINT = O / "dk_joint42_128_20261220_r1"
JOBS = {
    "continue": OLD / "continue01",
    "demo": OLD / "demo01",
    "a": JOINT / "a02",
    "b": JOINT / "b02",
}
RULE = SRC / "判据.md"
BASE_RULE = O / "tutor_readout20_20261220_r1/复核约定.md"


def files():
    ps = [
        PANEL,
        TOK,
        OLD / "demo_source.jsonl",
        JOINT / "sources.jsonl",
        RULE,
        BASE_RULE,
    ]
    for j in JOBS.values():
        ps += [
            j / p
            for p in (
                "returned.json",
                "verified.json",
                "result/done.json",
                "result/steps.jsonl",
                "result/rollouts.jsonl",
                "payload/fit.jsonl",
                "payload/bind.json",
                "payload/code.zip",
                "payload/learn.py",
                "payload/gpu.py",
            )
        ]
    return {str(p): sha(p) for p in ps}


def seal(dest):
    shutil.copyfile(RULE, dest / RULE.name)
    dump(
        dest / "pinned.json",
        dict(
            inputs=files(),
            judgment=sha(RULE),
            source=sha(BASE_RULE),
            seed=20261220,
            api=0,
            steps=0,
            student_generation=False,
        ),
    )
    print("Criteria locked", sha(RULE))


def checked(stage, filename):
    assert re.fullmatch("[a-z][a-z0-9_]+", stage)
    d = OUT / stage
    r = read(d / "status.json")
    assert r["status"] == "done" and r["files"][filename] == sha(d / filename)
    return d / filename


def preflight():
    p = read(checked("seal01", "pinned.json"))
    assert p["inputs"] == files() and p["judgment"] == sha(RULE)
    return p


def program():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    cmd, tag, *args = sys.argv[1:]
    if cmd == "show":
        start, end = map(int, args)
        a = rows(checked(tag, "deck.jsonl"))
        w = read(checked("witness01", "answers.json"))
        q = None
        for rec in a[start - 1 : end]:
            if q != rec["question"]:
                q = rec["question"]
                print(q, rec["statement"].replace("$$", ""), "\n验算", w[q])
            print(str(rec["j"]) + ". " + rec["text"].replace("\n", "|"))
        return
    assert re.fullmatch("[a-z][a-z0-9_]+", tag)
    d = OUT / tag
    d.mkdir(parents=True)
    code = d / "code"
    code.mkdir()
    for f in list(SRC.glob("*.py")) + list(SRC.glob("*.md")):
        shutil.copyfile(f, code / f.name)
    clock = lambda: dt.datetime.now().astimezone().isoformat()
    dump(
        d / "config.json",
        dict(
            begin=clock(),
            args=sys.argv[1:],
            rule=sha(RULE),
            code={p.name: sha(p) for p in code.iterdir()},
            python=sys.version,
            api=0,
            student_generation=False,
        ),
    )
    ok = False
    try:
        with (
            (d / "run.log").open("x", encoding="utf8") as f,
            contextlib.redirect_stdout(f),
            contextlib.redirect_stderr(f),
        ):
            try:
                if cmd == "seal":
                    seal(d)
                else:
                    preflight()
                    if cmd == "deck":
                        from .targets import deck

                        deck(d, *args)
                    elif cmd == "witness":
                        from .witness import run

                        run(d, *args)
                    else:
                        from .review import run

                        run(cmd, d, *args)
                ok = True
            except BaseException:
                traceback.print_exc()
                raise
    finally:
        dump(
            d / "status.json",
            dict(
                end=clock(),
                status="done" if ok else "failed",
                files={
                    p.relative_to(d).as_posix(): sha(p)
                    for p in d.rglob("*")
                    if p.is_file()
                },
                api=0,
                steps=0,
            ),
        )
        print(d, "done" if ok else "failed")
        print((d / "run.log").read_text("utf8")[-970:])


if __name__ == "__main__":
    program()
