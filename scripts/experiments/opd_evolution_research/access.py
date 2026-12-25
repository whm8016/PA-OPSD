"""Read-only queue snapshot, signed transport test and hash verification. No model forward."""
import os,ctypes,subprocess as sp,shutil
from pathlib import Path
os.environ['TUTOR_CLAIMS_PORT']='21647'
from ..study_cards.math_teacher import access,ship
from ..study_cards.math_teacher.access import ssh,scp,host,GPU,PY,MODEL,identity
from .common import ROOT, BASE,PARENT, START, parent_check, write, sha, read, lines
WHERE='opsd-bupt/runs/opd_evolution_research/20261218_r1'
ADAPTER='$HOME/opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform/adapter'
PIN=BASE/'math_state_20261218_r1/autodl01/pin.json'
GUARD=r"""
date -Is
nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
ps -u "$(whoami)" -o pid=,comm=,args= | awk '$2 ~ /python|bash|torchrun|accelerate|vllm|tmux|screen|nohup|queue|watch|sleep|flock/ && $0 !~ /awk/ {print "task",$1,$2}'
if command -v squeue >/dev/null;then squeue -h -u "$(whoami)" -o "task %i";else echo no-squeue;fi
if command -v atq >/dev/null;then atq|awk '{print "task",$1}';else echo no-atq;fi
if command -v lslocks >/dev/null;then lslocks -n -o PID,COMMAND,PATH|awk '/opsd|gpu|queue/{print "task",$1,$2}';fi
"""
def storage():
    return {d:shutil.disk_usage(d).free for d in ['C:/','D:/']}
def snapshot():
    info=ssh(identity()+GUARD)
    g=info.splitlines()[1].split(',')
    assert g[0]==GPU
    return dict(remote=info,free=storage(),idle=(int(g[1])>23400 and int(g[2])==0 and 'task ' not in info and 'MiB' not in info))
def run(out):
    lines(out/'samples.jsonl',[])
    assert storage()['C:/']>10*2**30 and not ctypes.windll.kernel32.GetConsoleWindow()
    assert ROOT.is_junction() and ROOT.resolve().drive.lower()=='c:'
    print('transport check',flush=True)
    dest=WHERE+'/'+out.name
    check=snapshot();write(out/'queue.json',check)
    print(check,flush=True)
    stamp=ssh(identity()+f'mkdir -p {WHERE};mkdir {dest};cd {dest};df -Ph .;hostname')
    print(stamp)
    scp(str(out/'config.json'),host+':'+dest+'/echo.json')
    scp(host+':'+dest+'/echo.json',str(out/'echo.json'))
    assert sha(out/'config.json')==sha(out/'echo.json')
    write(out/'echo_check.json',dict(console=False,flags=sp.CREATE_NO_WINDOW,port=access.PORT,
      roundtrip=True,transfer=sha(access.transfer.__file__)))
    pin=read(PIN)
    assert len(pin['verified'])==9 and pin['base_revision']=='a09a35458c702b33eeacc393d103063234e8bc28'
    stamp=ssh(identity()+f"""cd {dest}
    (cd {MODEL};sha256sum {' '.join(sorted(pin['verified']))}) > base.sha
    (cd {ADAPTER};sha256sum adapter_config.json adapter_model.safetensors) > parent.sha
    {PY} -B -c 'import sys,importlib.metadata as m; print(sys.version);print([m.version(n) for n in ("torch","transformers","peft","tokenizers")])' > versions.txt
    cat versions.txt; cat parent.sha
    """)
    print(stamp)
    for name in ['base.sha','parent.sha','versions.txt']:
        scp(host+':'+dest+'/'+name,str(out/name))
    def sums(k):return {f:h for h,f in (x.split() for x in (out/k).read_text('utf8').splitlines())}
    assert sums('base.sha')==pin['verified']
    assert sums('parent.sha')=={x:sha(PARENT/'adapter'/x) for x in ['adapter_model.safetensors','adapter_config.json']}
    assert sums('parent.sha')['adapter_model.safetensors']==START
    write(out/'ready.json',dict(base=pin['verified'],parent=sums('parent.sha'),snapshot=parent_check(),host=GPU,api=0,steps=0))
    print('verified',GPU)
