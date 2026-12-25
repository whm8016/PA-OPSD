"""Two idle snapshots on the verified instances, only after the final job is back."""
from .v5_run import R,read,sha,dump,gpu
from ..tutor_loss20 import idle
from pathlib import Path
import sys,time
out=Path(sys.argv[1]);port=int(sys.argv[2]);assert port in [21592,21647]
tasks=[(f'{task}01_{port}',f'gpu_{task}01_{port}') for task in ('probe','full')]
if port==21592:tasks.append((sys.argv[3] if len(sys.argv)>3 else 'delta01','gpu_delta01_21592'))
cfg=read(R/'pack01/config.json');uuid=cfg['gpu'][str(port)]['uuid']
dump(out/'config.json',dict(port=port,uuid=uuid,tasks=tasks,source=sha(Path(__file__))))
for monitor,name in tasks:
    while not (R/monitor/'exit.txt').exists():time.sleep(10)
    dest=R/name
    receipt=read(R/monitor/'verified.json')
    assert receipt['uuid']==uuid
    assert sha(dest/'return.tgz')==read(dest/'transfer.json')['sha']
    assert sha(dest/'result/responses.jsonl')==receipt.get('hash',receipt.get('raw'))
    assert read(dest/'result/stats.json')['updates']==0
ssh,_=gpu.transit(port)
cmd=f"""set -eu
nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
ps -u "$(id -un)" -o comm= | grep -E '^(python[0-9.]*|flock|accelerate|torchrun|sbatch|sleep|nohup|tmux|screen|queue)$' || true
if command -v squeue >/dev/null; then squeue -h -u "$(id -un)" -o '%i %T'; fi
flock -n "$HOME/opsd-bupt/experiment-{uuid}.lock" true || echo locked"""
checks=[]
for j in range(2):
    if j:time.sleep(10)
    for k in range(4):
        try:
            checks.append(ssh(cmd).strip());break
        except RuntimeError:
            if k==3:raise
            time.sleep(10)
ok=all(len(t.splitlines())==1 and t.startswith(uuid) and int(t.split(',')[1])>20500 and int(t.split(',')[2])==0 for t in checks)
dump(out/'status.json',dict(port=port,checks=checks,idle=ok,verified=True,released=False,at=time.time()))
print(port,checks)
if ok:
    idle.PORT=port
    idle.notify(out)
