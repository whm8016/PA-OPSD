import sys, subprocess, ctypes, re
from pathlib import Path
from ...skill_evolution.transfer import call, opts
from ..math_teacher import ship
from ...opd_evolution_research.adaptive.bridge import Bridge
from types import SimpleNamespace
from ...opd_evolution_research.adaptive.panel import dump, read, sha

root = Path("outputs/pa_opsd/teacher_clean_20261219_r1")


def main():
    tag, mode, *args = sys.argv[1:]
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    host = "EXAMPLE_USER@gpu.example.invalid"
    port = "21647"
    flags = [*opts, "-o", "HostKeyAlias=[gpu.example.invalid]:21592"]
    ship.host = host
    ship.ssh = lambda cmd: call("ssh", *flags, "-p", port, host, cmd)
    ship.scp = lambda a, b: call("scp", *flags, "-q", "-P", port, str(a), str(b))
    ship.WHERE = "opsd-bupt/runs/" + root.name
    uuid = ship.ssh("nvidia-smi --query-gpu=uuid --format=csv,noheader").strip()
    print(uuid)
    assert re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", uuid)
    ship.identity = lambda: (
        'set -eu; umask 077; test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = '
        + uuid
        + "; "
    )
    ctl = SimpleNamespace(ship=ship, root=root)
    queue = Bridge.queue(ctl)
    print("queue", queue)
    if mode == "probe":
        print(
            ship.ssh(
                ship.identity()
                + "date -Is; nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv; test -x "
                + ship.PY
                + "; test -d "
                + ship.MODEL
                + "; mkdir -p "
                + ship.WHERE
            )
        )
        src = root / (tag + ".json")
        dump(
            src,
            dict(
                host=host,
                port=port,
                uuid=uuid,
                flags=subprocess.CREATE_NO_WINDOW,
                console=False,
            ),
        )
        dest = host + ":" + ship.WHERE + "/" + src.name
        ship.scp(src, dest)
        ship.scp(dest, root / (tag + ".echo"))
        assert sha(src) == sha(root / (tag + ".echo"))
        print("SSH and SCP verified")
        return
    assert uuid == read(root / (args[0] + ".json"))["uuid"]
    if mode == "check":
        return
    if mode == "remind":
        assert not queue and not Bridge.queue(ctl)
        assert [read(root / name / "verified.json")["n"] for name in args[1:]] == [203,54,72]
        msg = "教师端验证的新一轮回复已回传并核验。GPU 及队列空闲，后续评分在本机进行。如暂时不用，请在北邮平台执行 停止 → 释放资源，并在回收站核对实例。"
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                'import ctypes,sys;ctypes.windll.user32.MessageBoxW(None,sys.argv[1],"OPSD",0x00010000)',
                msg,
            ],
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        dump(
            root / (tag + ".json"),
            dict(reminder_pid=process.pid, empty_checks=2, released=False),
        )
        return
    from .panel import verify, package

    out = root / tag
    if mode == "run":
        assert not queue
        if args[1].startswith("planabstract"):
            from .abstract import audit as check
        elif args[1].startswith("plananchor"):
            from .anchor import audit as check
        else:
            from .audit import check

        assert check(root / args[1]) == read(
            root / ("audit" + args[1].removeprefix("plan") + ".json")
        )
        out.mkdir()
        payload = package(root / args[1], out)
        cmd = (
            'flock -n -E 96 "$HOME/opsd-bupt/experiment-gpu.lock" '
            + ship.PY
            + " -B -u forward.py "
            + ship.MODEL
        )
        dest = ship.launch(out, payload, cmd, 2100)
    else:
        assert mode == "collect"
        out = root / args[2]
        dest = read(out / "launched.json")["remote"]
    ship.collect(out, dest, 2100)
    verify(root / args[1], out)
    print("queue after", Bridge.queue(ctl))


if __name__ == "__main__":
    main()
