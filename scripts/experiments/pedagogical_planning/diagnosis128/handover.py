"""Double-check return archives, GPU and queue. Only display a manual release reminder."""

import ctypes, os, subprocess, sys, time, datetime
from .run import PORTS, ROOT

UUID = PORTS["21592"]
from ..structure128.build import sha, load, save

title = "LongTutor 第二路 Qwen 128 人训练和原版评测已回传 · 北邮 21592"


def now():
    return datetime.datetime.now().astimezone().isoformat()


def idle(p):
    os.environ["TUTOR_CLAIMS_PORT"] = "21592"
    from ...tutor_claims.transport import ssh, PORT

    assert PORT == "21592"
    stages = ["prior02", "prior_dev02", "prior_probe01"]
    assert (ROOT / "verify02/verified.json").is_file()
    assert (ROOT / "prior_read01/verified.json").is_file()
    for n in stages:
        d = ROOT / n
        manifest = load(d / "returned.json")
        assert manifest["archive"] == sha(d / "return.tar")
        assert all(sha(d / f) == h for f, h in manifest["files"].items())
    snap = ssh(
        'set -e;cd "$HOME/opsd-bupt/runs/'
        + ROOT.name
        + '";date -Is;sha256sum '
        + " ".join(k + "/return.tar" for k in stages)
        + """
echo START
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
ps -u "$(whoami)" -o pid=,comm= | awk '$2 ~ /python|torchrun|accelerate|vllm|tmux|screen|nohup|queue|watch|sleep|flock/ {print $1,$2}'
if command -v squeue >/dev/null;then squeue -h -u "$(whoami)" -o %i;fi
if command -v atq >/dev/null;then atq;fi
flock -n "$HOME/opsd-bupt/experiment-gpu.lock" true || echo locked
flock -n "$HOME/opsd-bupt/experiment-GPU-79418353-64b7-50fa-90c9-0d36c9aafdda.lock" true || echo locked
flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218_GPU-79418353-64b7-50fa-90c9-0d36c9aafdda.lock" true || echo locked
flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218.lock" true || echo locked
"""
    )
    with (p / "queue.log").open("a", encoding="utf8") as f:
        print(now(), snap, file=f)
    for k in stages:
        assert (
            load(ROOT / k / "returned.json")["archive"] + "  " + k + "/return.tar"
            in snap
        )
    a = snap.strip().split("START\n")[-1].splitlines()
    print(a, flush=True)
    return (
        len(a) == 1
        and a[0].startswith(UUID + ",")
        and int(a[0].split(",")[1]) < 800
        and int(a[0].split(",")[2]) == 0
    )


if __name__ == "__main__":
    op, tag = sys.argv[1:]
    p = ROOT / tag
    if op == "hidden":
        p.mkdir()
        x = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", __spec__.name, "notify", tag],
            creationflags=subprocess.CREATE_NO_WINDOW,
            capture_output=True,
        )
        (p / "output.log").write_bytes(x.stdout + x.stderr)
        print((x.stdout + x.stderr).decode("utf8", "replace"))
        sys.exit(x.returncode)
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    if op == "show":
        msg = "第二路 Qwen 128 人训练和原版评测对照已回传。北邮 21592 刚才两次检查空闲。如无后续任务，请到平台执行停止 → 释放资源，并在回收站核对实例。"
        rc = ctypes.windll.user32.MessageBoxW(
            None, msg, title, 0x00040000 | 0x00010000 | 0x40
        )
        save(p / "popup.json", dict(time=now(), result=rc))
        sys.exit()
    assert op == "notify"
    if idle(p):
        time.sleep(5)
        if idle(p):
            proc = subprocess.Popen(
                [sys.executable, "-B", "-X", "utf8", "-m", __spec__.name, "show", tag],
                creationflags=subprocess.CREATE_NO_WINDOW,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for _ in range(65):
                time.sleep(0.15)
                if ctypes.windll.user32.FindWindowW(None, title) or (
                    (p / "popup.json").exists() and load(p / "popup.json")["result"] > 0
                ):
                    break
            else:
                raise RuntimeError("notice failed")
            save(
                p / "notice.json",
                dict(time=now(), pid=proc.pid, released="unconfirmed"),
            )
            print("notice verified")
