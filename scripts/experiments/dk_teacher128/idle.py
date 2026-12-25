"""Only notify after all local products match the returned digests and the device is idle."""

import ctypes
import time

from ..skill_evolution.transfer import call, host, opts
from . import ARMS, R, dump, hidden, read, sha


def main():
    hidden()
    assert not (R / "release_requested.json").exists()
    for arm in ["draft"] + ARMS:
        for pref in ["smoke_", ""]:
            job = R / (pref + arm + "01")
            receipt = read(job / "returned.json")
            assert receipt["exit"] == 0 and read(job / "verified.json")["arm"] == arm
            assert sha(job / "return.tar") == receipt["archive"]
            for f, h in receipt["files"].items():
                assert sha(job / f) == h
    dev = read(R / "plan.json")
    assert dev["fit"] == 128 and dev["dev"] == 140
    gpu = "GPU-8c0948a6-c2e0-57ec-9b05-beabc254d42b"
    cmd = f'''set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{gpu}"
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
if command -v squeue >/dev/null; then squeue -h -u "$(whoami)" -o '%i'; fi
if command -v atq >/dev/null; then atq; fi
ps -u "$(whoami)" -o pid=,comm= | awk '$2 ~ /python|torchrun|accelerate|vllm|tmux|screen|nohup|queue|watch|sleep|flock/ {{print $1,$2}}'
flock -n "$HOME/opsd-bupt/experiment-{gpu}.lock" true
flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218_{gpu}.lock" true'''
    status = call("ssh", *opts, "-p", "21592", host, cmd)
    print(status, flush=True)
    assert len(status.strip().splitlines()) == 1
    uuid, mem, util = map(str.strip, status.strip().split(","))
    assert uuid == gpu and int(mem) < 800 and int(util) == 0
    message = "北邮 21592 的 DeepSeek 对照四组均已完成，结果和权重已回传核验。GPU、后台及队列均空闲。请到平台对 21592 执行“停止 → 释放资源”，并在回收站核对。评分在本机运行，不依赖显卡。请勿操作另一台 21647。"
    dump(
        R / "release_requested.json",
        dict(
            time=time.time(), port=21592, status=status, released=False, message=message
        ),
    )
    rc = ctypes.windll.user32.MessageBoxW(
        None, message, "OPSD · 北邮 21592 已空闲", 0x00010040
    )
    dump(R / "release_popup.json", dict(result=rc, time=time.time()))
    assert rc


if __name__ == "__main__":
    main()
