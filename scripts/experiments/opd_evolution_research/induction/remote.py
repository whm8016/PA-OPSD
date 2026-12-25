import sys, subprocess, datetime, shutil, time
from . import *
from ..adaptive.bridge import Bridge


def run(root, server, port, uuid, steps):
    plan = read(root / "plan.json")
    gpu = Bridge(root, server, int(port), uuid)
    s = gpu.ship
    for stage in steps:
        assert stage not in ("formal", "train")
        mode = "short" if stage not in ("pilot", "forward") else stage
        arm = stage if mode == "short" else "replay"
        assert arm in (
            "replay",
            "original",
            "uniform",
            "optional",
            "no_opener",
            "citation",
            "phrase",
            "both",
        )
        if mode != "pilot":
            assert read(root / "pilot/verified.json")["n"] == 4
        if mode == "short":
            assert read(root / "forward/verified.json")["n"] == 420
        assert not gpu.queue()
        out = root / stage
        out.mkdir()
        p = out / "payload"
        shutil.copytree(root / "prepared", p)
        assert {f.name: sha(f) for f in p.iterdir()} == plan["inputs"]
        dump(p / "bind.json", dict(**plan, mode=mode, arm=arm))
        cmd = (
            'flock -n -E 96 "$HOME/opsd-bupt/experiment-gpu.lock" '
            + s.PY
            + " -B -u gpu.py "
            + s.MODEL
            + " $HOME/opsd-bupt/runs/matched420_bupt_20261215_r1/sft420/adapter"
        )
        dest = s.launch(out, p, cmd, 2400)
        s.collect(out, dest, 2400)
        r = out / "result"
        done = read(r / "done.json")
        assert done["bind"] == sha(p / "bind.json") and (done["mode"], done["arm"]) == (
            mode,
            arm,
        )
        if mode != "short":
            items = rows(r / "replay.jsonl")
            assert len(items) == (4 if mode == "pilot" else 420) and not done["updates"]
            for i, v in enumerate(items):
                assert v["idx"] == i and all(
                    len(v["views"][k]["kl"]) == 64
                    for k in ["public", "original", "no_opener", "optional"]
                )
            if mode == "forward":
                assert items[:4] == rows(root / "pilot/result/replay.jsonl")
        else:
            items = rows(r / "traces.jsonl")
            assert len(items) == 4 and done["updates"] == 1 and done["changed"] == 196
            assert len(rows(r / "outputs.jsonl")) == 4 and all(
                x["error"] < 0.02 for x in items
            )
            if arm in ("uniform", "optional", "original", "no_opener"):
                assert [x["tokens"] for x in items] == [
                    x["y"] for x in rows(p / "tasks.jsonl")[:4]
                ]
        dump(out / "verified.json", dict(n=len(items), **done))
        print(stage, "verified")
    if "release" in sys.argv[:2]:
        assert not gpu.queue()
        time.sleep(2)
        assert not gpu.queue()
        msg = f"{port} 研究一前向和短批已回传，GPU 和队列空闲。如暂时不用，请到北邮平台停止 → 释放资源，并在回收站核对。"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                'import ctypes,sys;ctypes.windll.user32.MessageBoxW(None,sys.argv[1],"OPSD",0x00010000)',
                msg,
            ],
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        dump(root / "reminder.json", dict(pid=proc.pid, released=False))


if __name__ == "__main__":
    op, name, server, port, uuid, *tasks = sys.argv[1:]
    root = OUT / name
    if op.startswith("launch"):
        log = root / (datetime.datetime.now().strftime("%H%M%S_%f") + ".log")
        with log.open("xb") as w:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    "-X",
                    "utf8",
                    "-m",
                    __package__ + ".remote",
                    "release" if op == "launch_final" else "go",
                    *sys.argv[2:],
                ],
                stdin=subprocess.DEVNULL,
                stdout=w,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        print(child.pid, log)
    else:
        run(root, server, port, uuid, tasks)
