"""Check a completed short run twice before asking the user to release the instance."""

import ctypes, time, sys, subprocess, datetime
from . import OUT, dump, read, sha
from ...skill_evolution.transfer import call, opts
from ..adaptive.bridge import Bridge


def check(root):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    info = read(root / "access.jsonl")
    summary = read(root / "short_check.json")
    assert set(summary) == {"both", "optional"}
    for k, n in [("pilot", 4), ("forward", 420), ("both", 4), ("optional", 4)]:
        f = root / k
        assert read(f / "verified.json")["n"] == n
        assert sha(f / "return.tar") == read(f / "returned.json")["archive"]
        assert all(
            sha(f / a) == h for a, h in read(f / "returned.json")["files"].items()
        )
    from types import SimpleNamespace

    def remote(cmd):
        return call("ssh", *opts, "-p", str(info["port"]), info["host"], cmd)

    identity = (
        'set -eu; test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = '
        + info["uuid"]
        + "; "
    )
    bridge = object.__new__(Bridge)
    bridge.root = root
    bridge.ship = SimpleNamespace(ssh=remote, identity=lambda: identity)
    evidence = []
    for _ in range(2):
        assert not bridge.queue()
        state = remote(
            identity
            + "date -Is; nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits"
        )
        free, used = map(int, state.strip().splitlines()[-1].split(","))
        assert free > 21300 and used == 0
        evidence.append(state)
        time.sleep(2)
    msg = f"北邮 {info['port']} 研究一前向和短批已回传，GPU 与队列空闲。请在平台执行 停止 → 释放资源，并在回收站核对实例。"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            'import ctypes,sys;ctypes.windll.user32.MessageBoxW(None,sys.argv[1],"OPSD",0x00010000)',
            msg,
        ],
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    dump(
        root / "release_check.json", dict(checks=evidence, pid=proc.pid, released=False)
    )


if __name__ == "__main__":
    folder = OUT / sys.argv[1]
    if len(sys.argv) == 2:
        with (
            folder / (datetime.datetime.now().strftime("%H%M%S_%f") + "_idle.log")
        ).open("xb") as w:
            p = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    "-m",
                    __package__ + ".idle",
                    folder.name,
                    "verify",
                ],
                stdin=subprocess.DEVNULL,
                stdout=w,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            print(p.pid)
    else:
        check(folder)
