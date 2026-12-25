from .common import *
import sys,ctypes,time,os
from ..history_retrieval420.live_gpu import transit,device
out=Path(sys.argv[1]);r=out.parent
port=21592;uuid=device(port)
ssh,_=transit(port)
assert not ctypes.windll.kernel32.GetConsoleWindow()
receipt=read(r/'train01_formal/checked.json')
assert read(r/'release01/verified.json')['adapter']==receipt['adapter'] and receipt['updates']==105
assert sha(r/'train01_formal/return.tgz')==read(r/'train01_formal/transfer.json')['sha']
cmd=f"""set -eu
nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
ps -u "$(id -un)" -o comm= | grep -E '^(python[0-9.]*|flock|accelerate|torchrun|sbatch|sleep|nohup|tmux|screen)$' || true
flock -n "$HOME/opsd-bupt/experiment-{uuid}.lock" true || echo locked
test "$(cat opsd-bupt/runs/{r.name}/train01_formal/exitcode)" = 0"""
res=[]
for i in range(2):
    res.append(ssh(cmd).strip())
    if not i:time.sleep(10)
ok=all(len(t.splitlines())==1 and t.startswith(uuid) and int(t.split(',')[1])>20500 and int(t.split(',')[2])==0 for t in res)
dump(out/'status.json',dict(port=port,logs=res,idle=ok,released=False,at=time.time()))
if ok:
    from ..tutor_loss20 import idle
    idle.PORT=port
    idle.notify(out)
else:print('not idle',res)
