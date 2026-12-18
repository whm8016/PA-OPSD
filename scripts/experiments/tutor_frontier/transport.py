"""Foreground only. Arguments are local run directory, SSH port, stage, action, optional input panel."""

from pathlib import Path
import sys, re, tarfile, uuid, datetime, json
from scripts.experiments.skill_evolution.transfer import call, opts, host, sha

out = Path(sys.argv[1])
port, stage, action = sys.argv[2:5]
assert (
    re.fullmatch(r"tutor_frontier_\d+_r\d+", out.name)
    and port.isdigit()
    and re.fullmatch(r"[a-z]+\d+", stage)
)
remote = "opsd-bupt/runs/" + out.name
path = remote + "/" + stage
flags = opts + ["-o", "HostKeyAlias=[10.160.17.102]:21592"]


def ssh(s):
    return call("ssh", *flags, "-p", port, host, s)


def scp(a, b):
    return call("scp", *flags, "-q", "-P", port, str(a), str(b))


def record(msg):
    with (out / "access.log").open("a", encoding="utf8") as f:
        print(
            datetime.datetime.now().astimezone().isoformat(), stage, action, msg, file=f
        )
    print(msg, flush=True)


def main():
    if action == "start":
        old = out.parent / "warm420_bupt_20261215_r1/train.tgz"
        pkg = out / (stage + ".tgz")
        directory = Path("scripts/experiments/tutor_frontier")
        with tarfile.open(old) as a, tarfile.open(pkg, "x:gz") as b:
            for m in a:
                if m.name.startswith(("inputs/", "run.sh")):
                    continue
                b.addfile(m, a.extractfile(m))
            for f in ("engine.py","train.py","task.py"):
                b.add(directory.parent/"tutor_loop"/f)
            b.add(out / sys.argv[5], arcname="panel")
            for module in ("task", "run", "training", "cycles", "ungated", "readout", "retention", "ordinary"):
                b.add(directory / (module + ".py"))
        record(
            ssh(
                f"mkdir -p {remote} && mkdir {path} && cd {path} && hostname && nvidia-smi --query-gpu=name,memory.free --format=csv"
            )
        )
        scp(pkg, host + ":" + path + "/in.tgz")
        record(
            ssh(
                f"cd {path} && echo '{sha(pkg)}  in.tgz'|sha256sum -c && tar xzf in.tgz && test -e pin/base_verification.json"
            )
        )
        mod = 'readout' if stage.startswith("eval") else 'ungated' if stage.startswith("open") else 'run'
        if stage.startswith("retain"):
            mod = "retention"
        if stage.startswith("plain"):
            mod = "ordinary"
        script = f"""set -eu
trap 'echo $? > exitcode' EXIT
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
date -Is
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -gt 22100
"$HOME/opsd-bupt/venv-official-opsd-cu128-20261209/bin/python" -u -m scripts.experiments.tutor_frontier.{mod} result {stage}
date -Is"""
        import shlex

        record(
            ssh(
                f"cd {path} && (nohup bash -c {shlex.quote(script)} >run.log 2>&1 </dev/null & echo $! >pid; cat pid)"
            )
        )
    elif action == "status":
        record(
            ssh(
                f"cd {path}; date -Is; cat exitcode 2>/dev/null || ps -p $(cat pid) -o pid,etime,cmd |cut -c1-94; tail -14 run.log; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv"
            )
        )
    elif action in ("get", "logs"):
        tag = stage + "_" + uuid.uuid4().hex[:7] if action == "logs" else stage
        target = out / (tag + ".tar")
        assert not target.exists()
        extra = "--exclude=*.safetensors" if action == "logs" else ""
        pre = "test -e exitcode && " if action == "get" else ""
        h = ssh(
            f"cd {path} && {pre}tar cf {tag}.tar {extra} result run.log pid $(ls exitcode 2>/dev/null) && sha256sum {tag}.tar"
        ).split()[0]
        scp(host + ":" + path + "/" + tag + ".tar", target)
        assert sha(target) == h
        dest = out / ("eval01_short" if tag=="eval01" else tag)
        dest.mkdir()
        with tarfile.open(target) as a:
            a.extractall(dest, filter="data")
        record([tag, h])
    else:
        raise ValueError(action)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        record(str(e))
        raise
