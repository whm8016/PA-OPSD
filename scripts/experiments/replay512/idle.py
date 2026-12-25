"""Notify only after verified transfer, two idle checks and no other queued GPU work."""

import sys
import time
import re
from . import R, hidden, sha, read, dump
from ..core26 import GPU, PORT
from ..skill_evolution.transfer import ssh
from ..tutor_loss20 import idle


def check():
    assert PORT == 21592
    raw = ssh(
        """set -eu
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
if command -v squeue >/dev/null; then squeue -h -u "$(whoami)" -o '%i'; fi
if command -v atq >/dev/null; then atq; fi
ps -u "$(whoami)" -o pid=,comm= | awk '$2 ~ /python|torchrun|accelerate|vllm|tmux|screen|nohup|queue|watch|sleep|flock/ {print $1,$2}'
"""
        + f"""
flock -n "$HOME/opsd-bupt/experiment-{GPU}.lock" true || echo locked
flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218_{GPU}.lock" true || echo queued"""
    )
    data = raw.strip().splitlines()
    device, mem, util = map(str.strip, data[0].split(","))
    assert device == GPU
    return dict(raw=raw, idle=len(data) == 1 and int(mem) < 800 and int(util) == 0)


if __name__ == "__main__":
    hidden()
    assert re.fullmatch("idle[0-9]+", sys.argv[1])
    folder = R / sys.argv[1]
    folder.mkdir()
    for job in R.glob("*/launched.json"):
        receipt = read(job.parent / "returned.json")
        assert receipt["exit"] == 0 and receipt["archive"] == sha(
            job.parent / "return.tar"
        )
        assert all(sha(job.parent / x) == h for x, h in receipt["files"].items())
    assert sum(x["n"] for x in read(R / "full02/verified.json").values()) == 700
    for i in range(2):
        result = check()
        dump(folder / f"check{i}.json", result)
        if not result["idle"]:
            sys.exit(0)
        if i == 0:
            time.sleep(4)
    idle.PORT = PORT
    idle.notify(folder)
