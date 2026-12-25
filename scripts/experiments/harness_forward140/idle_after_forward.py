"""Only alert for this experiment's confirmed GPU, after transfer and two idle checks."""
from .common import *
from ..history_retrieval420.live_gpu import device,transit
from ..tutor_loss20 import idle
import ctypes,sys,time
out=Path(sys.argv[1]);port=21647
assert not ctypes.windll.kernel32.GetConsoleWindow()
f=ROOT/'full01_21647'
r=read(ROOT/'watch_full01_21647/verified.json')
assert r['n']==280 and r['hash']==sha(f/'result/responses.jsonl')
assert read(f/'transfer.json')==dict(sha=sha(f/'return.tgz'),port=port)
assert r['receipt']['adapter']==PIN and r['receipt']['before']==r['receipt']['after']
assert b''.join((ROOT/f'stream01/block{j:02}.jsonl').read_bytes() for j in range(14))==(f/'result/responses.jsonl').read_bytes()
assert not any((x/'requested.json').exists() for x in ROOT.glob('idle*') if x!=out)
uuid=device(port);ssh,_=transit(port)
dump(out/'config.json',dict(port=port,source=sha(Path(__file__)),responses=r['hash'],transfer=sha(f/'return.tgz'),uuid=uuid))
command=f"""set -eu
test "$(cat opsd-bupt/runs/{ROOT.name}/{f.name}/exitcode)" = 0
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
ps -u "$(id -un)" -o comm= | grep -E '^(python[0-9.]*|flock|accelerate|torchrun|sbatch|srun|sleep|nohup|tmux|queue|screen)$' || true
flock -n "$HOME/opsd-bupt/experiment-{uuid}.lock" true || echo locked
if command -v squeue >/dev/null; then squeue -h -u "$(id -un)" -o '%i %T' || echo check-scheduler; fi
if command -v atq >/dev/null; then atq || echo check-atq; fi"""
logs=[]
for j in range(2):
    logs.append(dict(at=time.time(),check=ssh(command).strip()))
    if not j:time.sleep(10)
ok=all(len(u.splitlines())==1 and u.split(',')[0]==uuid and int(u.split(',')[1])<800 and int(u.split(',')[2])==0
       for u in (t['check'] for t in logs))
dump(out/'status.json',dict(port=port,logs=logs,idle=ok,released=False))
if ok:
    idle.PORT=port
    idle.notify(out)
else:print('No idle alert.',logs)
