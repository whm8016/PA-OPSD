"""Fetch and check only the authorized original-order responses when each complete file is sealed."""

import sys, time, subprocess as sp, ctypes
from scripts.experiments.skill_evolution.transfer import ssh, scp, host
from .task import *

ARMS = ["start", "live", "fixed"]


def check(o, arm):
    folder = o / "content" / arm
    src = folder / "responses.jsonl"
    base = o.parent / "grounded_opd_bupt_20261215_r1/uniform"
    h = digest(
        base / "adapter/adapter_model.safetensors"
        if arm == "start"
        else o / f"fit01/result/{arm}3/adapter_model.safetensors"
    )
    assert read(folder / "weight.json")["sha"] == h
    assert read(o / "fit01/verified.json")["ok"]
    actual = rows(src)
    orig = rows(base / "generate/responses.jsonl")
    assert len(actual) == len(orig) == 140
    same = 0
    for x, z in zip(actual, orig, strict=True):
        assert all(x[k] == z[k] for k in ["id", "prediction", "prompt"])
        assert len(x["tokens"]) <= 192
        same += x["content"] == z["content"]
    q = dict(arm=arm, view="A", n=140, adapter=h, responses=digest(src), unchanged=same)
    if (folder / "verified.json").exists():
        assert read(folder / "verified.json") == q
    else:
        write(folder / "verified.json", q)
    print(q, flush=True)


def fetch(o, arm):
    remote = f"opsd-bupt/runs/{o.name}/read01/result"
    folder = o / "content" / arm
    if (folder / "verified.json").exists():
        return check(o, arm)
    folder.mkdir(parents=True, exist_ok=True)
    for name, f in [
        (arm + "_A.jsonl", "responses.jsonl"),
        (arm + ".json", "weight.json"),
    ]:
        h = ssh(
            f'cd {remote} && test "$(wc -l < {arm}_A.jsonl)" -eq 140 && sha256sum {name}'
        ).split()[0]
        dest = folder / f
        if not dest.exists():
            scp(host + ":" + remote + "/" + name, str(dest))
        assert digest(dest) == h
    check(o, arm)


def run(o, arm, args):
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow() and arm in ARMS
    fetch(o, arm)
    if args == ["fetch"]:
        return
    assert args in [["preflight"], ["score"], ["retry"]]
    output = o / "content" / arm
    dest = output / (args[0] + "_" + str(time.time_ns()) + ".log")
    with dest.open("x", encoding="utf8") as log:
        for extra in [["--preflight"]] + (
            []
            if args == ["preflight"]
            else [["--authorized-420"] + (["--retry"] if args == ["retry"] else [])]
        ):
            rc = sp.run(
                [sys.executable, "-X", "utf8", "-u", str(o / "grade.py"), arm, *extra],
                stdout=log,
                stderr=sp.STDOUT,
                creationflags=sp.CREATE_NO_WINDOW,
            ).returncode
            if rc:
                raise RuntimeError(f"check {dest} exit {rc}")


if __name__ == "__main__":
    if sys.argv[1] == "hidden":
        rc = sp.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-u",
                "-m",
                "scripts.experiments.tutor_repair.stage_scores",
                *sys.argv[2:],
            ],
            capture_output=True,
            creationflags=sp.CREATE_NO_WINDOW,
        )
        print(rc.stdout.decode("utf8", "replace"), rc.stderr.decode("utf8", "replace"))
        sys.exit(rc.returncode)
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
