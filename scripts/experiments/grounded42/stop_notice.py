"""Use the verified returns for all launched stages after the user stopped future probes."""
import os,sys,subprocess
from . import R,sha,read,dump,hidden
from . import recover,returned_generations,idle
from ..skill_evolution.transfer import call,opts,host


def check():
    hidden()
    d=R/'idle01'
    y=read(d/'verified.json')
    assert y['idle'] and y['port']==recover.PORT==21592 and y['uuid']==recover.GPU
    assert not y['released'] and y['files']==sha(d/'artifacts.json')
    for f in ('first','second'):
        obs=read(d/(f+'.json'))
        assert obs['idle'] and not obs['queue'] and obs['gpu'].split(',')[0]==recover.GPU
    with recover.use():
        seen=returned_generations.files()
    assert seen==read(d/'artifacts.json')['jobs'] and y['returned']==len(seen)==16
    for k in ('math_fit02','state_fit03','trim_fit03'):
        assert seen[k]['exit']==0 and read(R/k/'verified.json')['n']==140
    assert not any(v.startswith(('recall_','relation_','depth_','probe_fit03','probe_fit04')) for v in seen)
    assert host=='EXAMPLE_USER@gpu.example.invalid'
    cmd='''set -eu
test "$(id -un)" = EXAMPLE_USER
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
if command -v squeue >/dev/null; then squeue -h -u "$(whoami)" -o %i;fi
if command -v atq >/dev/null; then atq;fi
ps -u "$(whoami)" -o pid=,comm= | awk '$2 ~ /python|torchrun|accelerate|vllm|tmux|screen|nohup|queue|watch|sleep|flock/ {print $1,$2}'
flock -n "$HOME/opsd-bupt/experiment-DEVICE.lock" true
flock -n "$HOME/opsd-bupt/.math_teacher_1218_DEVICE.lock" true
'''.replace('DEVICE',recover.GPU)
    evidence=call('ssh',*opts,'-p','21592',host,cmd).strip()
    assert len(evidence.splitlines())==1
    gpu,used,load=map(str.strip,evidence.split(','))
    assert gpu==recover.GPU and int(used)<800 and int(load)==0
    h=R/'idle02';h.mkdir()
    dump(h/'verified.json',dict(previous=sha(d/'verified.json'),device=evidence,port=21592,at=idle.now(),
         user_stop_after_current=True,verified=len(seen),released=False,notice_requested=True))
    idle.notice.PORT=21592
    idle.notice.notify(h)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Require assertions')
    if sys.argv[1:]==['start']:
        assert os.name=='nt'
        with (R/'stop_notice.log').open('xb') as f:
            p=subprocess.Popen([sys.executable,'-X','utf8','-B','-u','-m',__package__+'.stop_notice','send'],
                  stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        print(p.pid)
    else:
        assert sys.argv[1:]==['send']
        check()
