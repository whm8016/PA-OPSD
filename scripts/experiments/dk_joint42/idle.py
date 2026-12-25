"""Record the verified end of 21592 use. The shared server still has follow-on work."""

import datetime
import os

from ..skill_evolution.transfer import call, host, opts
from . import DEVICES, R, dump, hidden, read, sha
from .checks import verify


def main():
    hidden()
    verify(R / "a01", "a", False)
    from .checks import repeat

    repeat()
    for stage in ("smoke", "det", "formal"):
        pair = read(R / (stage + "_pair.json"))
        assert pair["matched"]
        for arm, tag in pair["tags"].items():
            assert sha(R / tag / "verified.json") == pair["sha"][arm]
            verify(R / tag, arm, stage != "formal")
    gpu = DEVICES[21592]
    script = f'''set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{gpu}"
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
if command -v squeue >/dev/null; then squeue -h -u "$(whoami)" -o '%i'; fi
if command -v atq >/dev/null; then atq; fi
ps -u "$(whoami)" -o pid=,comm= | awk '$2 ~ /python|torchrun|accelerate|vllm|tmux|screen|nohup|queue|watch|sleep|flock/ {{print $1,$2}}'
flock -n "$HOME/opsd-bupt/experiment-{gpu}.lock" true
flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218_{gpu}.lock" true'''
    status = call("ssh", *opts, "-p", "21592", host, script)
    print(status)
    now = datetime.datetime.now().astimezone()
    dump(
        R / ("idle_" + now.strftime("%H%M%S_%f") + ".json"),
        dict(at=now.isoformat(), status=status),
    )
    assert len(status.strip().splitlines()) == 1
    uuid, mem, util = map(str.strip, status.strip().split(","))
    assert uuid == gpu and int(mem) < 800 and int(util) == 0
    pending = R.parent / "tutor_feedback20_20261220_r1"
    assert pending.is_dir()
    p = R / "handoff_21592.json"
    old = read(p)
    assert old["port"] == 21592 and not old["ready"]
    dump(R / "handoff_start.json", old)
    tmp = R / "handoff_next.json"
    dump(
        tmp,
        dict(
            ready=True,
            can_handoff=True,
            available=True,
            port=21592,
            uuid=gpu,
            checked=now.isoformat(),
            timestamp=now.isoformat(),
            status="ready",
            verified=True,
            returned=True,
            verified_artifacts=read(R / "formal_pair.json"),
            gpu=status,
            gpu_idle=True,
            queue_empty=True,
            other_processes=[],
            queued=[],
            more_dk_gpu_jobs=False,
            next="tutor_feedback20",
            further_actions="check live availability before use; notify after C/D if idle",
            released=False,
            release_reminder=False,
        ),
    )
    os.replace(tmp, p)
    print("A/B verified, handed off for pending 21592 work", now.isoformat())


if __name__ == "__main__":
    main()
