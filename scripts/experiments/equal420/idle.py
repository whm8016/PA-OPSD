"""Send the release reminder after verified return and an idle BUPT device."""
import ctypes
import re
from datetime import datetime

from ..dk_teacher128 import hidden
from ..skill_evolution.transfer import call, host, opts
from .prepare import GPU, PORT, RUN, read, sha, write


def idle(tag):
    hidden()
    verified = read(RUN/tag/"verified.json")
    returned = read(RUN/tag/"returned.json")
    assert verified["mode"] == "formal" and verified["updates"] == 105
    assert returned["exit"] == 0 and all(sha(RUN/tag/p)==h for p,h in returned["files"].items())
    cmd=f'''set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{GPU}"
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
if command -v squeue >/dev/null; then squeue -h -u "$(whoami)" -o '%i'; fi
if command -v atq >/dev/null; then atq; fi
ps -u "$(whoami)" -o pid=,comm= | awk '$2 ~ /python|torchrun|accelerate|vllm|tmux|screen|queue|watch|flock/ {{print $1,$2}}'
flock -n "$HOME/opsd-bupt/experiment-{GPU}.lock" true
flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218_{GPU}.lock" true'''
    output=call("ssh",*opts,"-p",str(PORT),host,cmd)
    lines=[line.strip() for line in output.splitlines() if line.strip()]
    match=re.fullmatch(rf"{GPU},\s*(\d+),\s*(\d+)",lines[0]) if lines else None
    confirmed=bool(match and len(lines)==1 and int(match[1])<800 and int(match[2])==0)
    write(RUN/"idle01.json",dict(confirmed=confirmed,output=output,released=False,time=datetime.now().isoformat()))
    if not confirmed:
        print("Other activity or incomplete idle check",output)
        return
    message=("第二轮 420 人等权训练的权重与 140 份首答已回传并核验。"
             "北邮 21592 空闲。请在网页操作“停止 → 释放资源”，并到回收站核对实例。"
             "教学评分在本机网关上执行。")
    result=ctypes.windll.user32.MessageBoxW(None,message,"OPSD 北邮资源提醒",0x00010040)
    write(RUN/"release_popup.json",dict(result=int(result),released=False,popup_called=True))
    assert result


if __name__=="__main__":
    import sys
    idle(sys.argv[1])
