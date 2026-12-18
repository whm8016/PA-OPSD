"""All SSH/SCP use project transport and no Windows consoles. One fresh stage per launch."""

import sys, subprocess as sp, tarfile, ctypes, datetime as dt, time, re
from .task import Path, read, write, digest
from scripts.experiments.skill_evolution.transfer import ssh, scp, host


def launch(o, stage, action):
    assert __debug__ and re.fullmatch(r"tutor_repair_\d+_r\d+", o.name)
    assert stage in ["smoke02", "fit01", "read01"] and action in [
        "check",
        "start",
        "get",
        "watch",
        "status",
        "verify",
        "queued",
    ]
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    remote = "opsd-bupt/runs/" + o.name
    src = Path(__file__).parent
    dest = remote + "/" + stage

    def log(*x):
        with (o / "access.log").open("a", encoding="utf8") as f:
            print(dt.datetime.now().astimezone().isoformat(), stage, action, *x, file=f)
        print(*x, flush=True)

    def sh(c):
        for attempt in range(5):
            try:
                s = ssh(c).strip()
                break
            except RuntimeError as exc:
                log("SSH failed", str(exc))
                if action not in ("watch", "status") or attempt == 4:
                    raise
                time.sleep(15)
        log(s)
        return s

    if action == "check":
        sh(
            'cd ~/opsd-bupt && hostname && date -Is && df -h . && nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv && venv-official-opsd-cu128-20261209/bin/python -c "import torch,sys;print(sys.version,torch.__version__,torch.version.cuda,torch.cuda.is_bf16_supported())"'
        )
        target = o / "transport.sha"
        scp(
            host
            + ":opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform/adapter/adapter_config.json",
            str(target),
        )
        assert (
            digest(target)
            == "16bbc533a256daa7ad47adf1afbb47a448d98f6ad16521edfb9a9a546d1fdb28"
        )
        log("SCP SSH hidden OK", host, 21592)
        return
    if action == "queued":
        assert stage in {"fit01","read01"} and (o / "smoke02/verified.json").exists()
        deadline = time.monotonic() + 4800
        queue = o.parent / ("grounded_order_20261216_r1" if stage=="fit01" else "grounded_replication_20261216_r2") / "watch.log"
        while time.monotonic() < deadline:
            if "returned all" in queue.read_text("utf8").splitlines()[-1]:
                log("Existing generation finished. Checking free memory.")
                break
            time.sleep(10)
        else:
            raise TimeoutError("No launch. Existing generation still pending.")
        return launch(o, stage, "start")
    if action == "start":
        assert "SCP SSH hidden OK" in (o / "access.log").read_text("utf8")
        free = sh("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits")
        assert int(free) > 23000
        assert not sh("nvidia-smi --query-compute-apps=pid --format=csv,noheader")
        prev = {"fit01": "smoke02", "read01": "fit01"}.get(stage)
        if prev:
            assert read(o / prev / "verified.json")["ok"]
            cfg = read(o / prev / "result/config.json")
            assert cfg["code"] == [digest(src / f) for f in ("runner.py", "task.py")]
            assert cfg["input"] == digest(o / "panel02/manifest.json")
        assert not (o / stage).exists()
        pkg = o / (stage + ".tgz")
        with tarfile.open(pkg, "x:gz") as t:
            for f in ("runner.py", "task.py", "run.sh"):
                t.add(src / f, arcname=f)
            t.add(o / "预注册.md", arcname="plan.md")
            for f in (o / "panel02").glob("*"):
                if f.name not in ["archive.jsonl", "meta.json"]:
                    t.add(f, arcname="panel/" + f.name)
        log("packet", digest(pkg))
        sh("set -e; mkdir -p " + remote + "; mkdir " + dest)
        scp(str(pkg), host + ":" + dest + "/packet.tgz")
        check = "set -e; cd " + dest + "; "
        sh(
            check
            + "echo '"
            + digest(pkg)
            + "  packet.tgz'|sha256sum -c -; tar xzf packet.tgz; bash -n run.sh"
        )
        pid = sh(
            check
            + "test $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -gt 23000; test ! -e run.log; nohup bash run.sh "
            + stage
            + " >run.log 2>&1 </dev/null & echo $!"
        )
        assert pid.isdigit()
        write(
            o / (stage + ".launch.json"),
            dict(
                pid=pid,
                dest=dest,
                hash=digest(pkg),
                time=dt.datetime.now().astimezone().isoformat(),
            ),
        )
        return
    if action in ("watch", "status"):
        while True:
            res = sh(
                "cd "
                + dest
                + " && tail -c 430 run.log; echo; nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv; if test -f exitcode; then echo END $(cat exitcode); fi"
            )
            if action == "status" or "END " in res:
                break
            time.sleep(40)
        return
    if action == "get":
        target = o / (stage + ".tar")
        assert not target.exists()
        h = sh(
            "set -e; cd "
            + dest
            + "; test -f exitcode; tar cf return.tar run.log exitcode $(if test -d result; then echo result; fi); sha256sum return.tar"
        ).split()[0]
        scp(host + ":" + dest + "/return.tar", str(target))
        assert h == digest(target)
        (o / stage).mkdir()
        with tarfile.open(target) as t:
            t.extractall(o / stage, filter="data")
        log("received", h, (o / stage / "exitcode").read_text().strip())
        return
    if action == "verify":
        from .review import verify

        log(verify(o, stage))


if __name__ == "__main__":
    if sys.argv[1] == "hidden":
        p = sp.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-u",
                "-m",
                "scripts.experiments.tutor_repair.transport",
                *sys.argv[2:],
            ],
            creationflags=sp.CREATE_NO_WINDOW,
            stdout=sp.PIPE,
            stderr=sp.STDOUT,
        )
        print(p.stdout.decode("utf8", "replace"), flush=True)
        sys.exit(p.returncode)
    launch(Path(sys.argv[1]), *sys.argv[2:])
