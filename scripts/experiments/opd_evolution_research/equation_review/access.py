"""No training, resume, scheduler or power controls. Verify the new path and pinned files."""
from .common import *
import ctypes, subprocess as sp, os, shutil
os.environ['TUTOR_CLAIMS_PORT']='21647'
from ...study_cards.math_teacher import access as remote, ship
from ...skill_evolution.transfer import call,opts,host
LOCATION='opsd-bupt/runs/opd_evolution_research/'+ROOT.name
GUARD=r"""
date -Is
nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | awk '{print "busy",$0}'
ps -u "$(id -un)" -o pid=,comm=,args= | awk -v me="$$" '$1!=me && $2 ~ /python|bash|torchrun|accelerate|vllm|tmux|screen|nohup|queue|watch|sleep|flock|train/ {print "busy",$1,$2}'
if command -v squeue >/dev/null;then squeue -h -u "$(id -un)" -o "busy %i";else echo no-squeue;fi
if command -v atq >/dev/null;then atq|awk '{print "busy",$1}';else echo no-atq;fi
if command -v lslocks >/dev/null;then lslocks -n -o PID,COMMAND,PATH|awk '/opsd|gpu|queue/{print "busy",$1,$2}';fi
"""

def snapshot():
    scr=remote.identity()
    s=remote.ssh(scr+GUARD)
    print(s,flush=True)
    return dict(receipt=s,idle='busy' not in s and remote.GPU in s
          and int(s.splitlines()[1].split(',')[1])>=21400 and int(s.splitlines()[1].split(',')[2])==0,
          free={d:shutil.disk_usage(d).free for d in ['C:/','D:/']})

def run(out):
    assert remote.PORT=="21647" and remote.GPU==read(prior('preflight01','ready.json'))['uuid']
    before=snapshot()
    write(out/'samples.json',dict(**before,steps=0,api=0,port=21647))
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    dest=LOCATION+'/'+out.name
    print(remote.ssh(remote.identity()+f'mkdir -p {LOCATION}; mkdir {dest}; cd {dest};df -h .'))
    remote.scp(str(out/'config.json'),host+':'+dest+'/echo.json')
    remote.scp(host+':'+dest+'/echo.json',str(out/'echo.json'))
    assert sha(out/'config.json')==sha(out/'echo.json')
    pin=read(ORIGIN.parent/'math_state_20261218_r1/autodl01/pin.json')
    known=pin['verified']
    assert known==read(prior('preflight01','ready.json'))['base'] and len(known)==9
    assert all(re.fullmatch(r'[a-zA-Z0-9._-]+',k) for k in known)
    r=remote.ssh(remote.identity()+f"""cd {dest}
(cd {remote.MODEL};sha256sum {' '.join(sorted(known))}) >base.sha
{remote.PY} -B -c 'import sys, importlib.metadata as m;print(sys.version);print([m.version(n) for n in ("torch","peft","transformers","tokenizers")])'
""")
    remote.scp(host+':'+dest+'/base.sha',str(out/'base.sha'))
    assert {k:v for v,k in (l.split() for l in (out/'base.sha').read_text().splitlines())}==known
    write(out/'ready.json',dict(base=known,env=r,console=0,ssh=sha(remote.transfer.__file__),
        roundtrip=True,app=sha(ship.__file__),gpu=remote.GPU,port=21647,api=0,updates=0))
    print('All nine hashes verified.',r)
