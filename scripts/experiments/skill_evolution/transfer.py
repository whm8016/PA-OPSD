"""Foreground only. All Windows transport processes use CREATE_NO_WINDOW."""

import datetime
import hashlib
import json
import subprocess as sp
import sys
import tarfile
from pathlib import Path

root = Path("outputs/pa_opsd/skill_evolution_20261213_r1")
repo = Path(__file__).parent
host = "u2025110011@10.160.17.102"
opts = [
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ConnectTimeout=10",
]
base = "opsd-bupt/runs/" + root.name


def call(*args):
    p = sp.run(
        args,
        stdout=sp.PIPE,
        stderr=sp.STDOUT,
        creationflags=getattr(sp, "CREATE_NO_WINDOW", 0),
        timeout=600,
        check=False,
    )
    s = p.stdout.decode("utf8", "replace")
    if p.returncode:
        raise RuntimeError(s)
    return s


def ssh(s):
    return call("ssh", *opts, "-p", "21592", host, s)


def scp(a, b):
    return call("scp", *opts, "-q", "-P", "21592", a, b)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def launch(name, cmd):
    archive = root / (name + ".tar.gz")
    with tarfile.open(archive, "x:gz") as pkg:
        for f in [
            *repo.glob("*.py"),
            root / "data03",
            root / "design.md",
            root / "external01.json",
            root / "clock03.json",
            root / "fresh01.json",
        ]:
            pkg.add(f, arcname=f.name)
    h = sha(archive)
    print(
        ssh(
            f"mkdir -p {base}; cd {base} && mkdir {name} && nvidia-smi --query-gpu=name,memory.free --format=csv"
        )
    )
    scp(str(archive), host + ":" + base + "/" + name + "/inputs.tgz")
    job = (
        "export PYTHONPATH=$PWD/../../bridge_opd_20261213_r3 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1; PY=$HOME/opsd-bupt/venv-official-opsd-cu128-20261209/bin/python; "
        + cmd
        + "; echo $? > exitcode"
    )
    s = f"set -e; cd {base}/{name}; echo '{h}  inputs.tgz'|sha256sum -c -; tar xzf inputs.tgz; nohup timeout --kill-after=25s $(( $(date -d 2026-12-13T09:15:00+0800 +%s) - $(date +%s) ))s bash -c '{job}' >run.log 2>&1 </dev/null & echo $!"
    pid = ssh(s)
    print(pid)
    (root / (name + ".launch.json")).write_text(
        json.dumps(
            {
                "pid": pid,
                "sha": h,
                "cmd": job,
                "time": str(datetime.datetime.now(datetime.timezone.utc)),
                "remote": base + "/" + name,
            }
        )
    )


def pull(name):
    print(
        ssh(
            f"cd {base}/{name} && test -f exitcode && find . -type f ! -name inputs.tgz ! -name manifest.sha256 ! -name results.tar -print0 | sort -z | xargs -0 sha256sum >manifest.sha256 && tar --exclude=inputs.tgz --exclude=results.tar -cf ../{name}.tar ."
        )
    )
    cache = Path.home() / "OPSD-artifacts/pa_opsd" / root.name
    dest = cache / name
    dest.mkdir(parents=True, exist_ok=True)
    link = root / name
    if not link.exists():
        call(
            "pwsh",
            "-NoProfile",
            "-Command",
            f"New-Item -ItemType Junction -Path '{link}' -Target '{dest}'",
        )
    assert link.resolve() == dest.resolve()
    f = cache / (name + ".tar")
    scp(host + ":" + base + "/" + name + ".tar", str(f))
    with tarfile.open(f) as z:
        z.extractall(dest, filter="data")
    lines = (dest / "manifest.sha256").read_text().splitlines()
    for line in lines:
        h, k = line.split("  ", 1)
        assert sha(dest / k) == h, k
    print(name, len(lines), "verified", (dest / "exitcode").read_text())
    (root / (name + ".verified.json")).write_text(
        json.dumps(
            {
                "files": len(lines),
                "sha": sha(f),
                "exitcode": (dest / "exitcode").read_text(),
            }
        )
    )


if __name__ == "__main__":
    if sys.argv[1] == "run":
        launch(*sys.argv[2:])
    elif sys.argv[1] == "pull":
        pull(sys.argv[2])
    else:
        print(
            ssh(
                f"cd {base}/"
                + sys.argv[2]
                + "; tail -12 run.log; cat exitcode; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv"
            )
        )
