"""Local dual-card dispatcher. Atomic claims, one GPU per arm, separate attempts."""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from .train import D, O, F, PIN, SRC, REMOTE, gpu, package, verify, sha, rows, dump, read
from .night_learn import teacher
from .corrections import plan
from ..history_retrieval420 import live_train
from ..expert21 import engine

PORTS=(21647,21592)
ORDER='DEFGH'
PINS={p:next(s.split(',')[0] for s in (D/f'access02/{p}.txt').read_text('utf8').splitlines() if s.startswith('GPU-')) for p in PORTS}
gpu.device=PINS.__getitem__
live_train.device=gpu.device

def mark(path,data):
    tmp=path.with_suffix('.tmp')
    dump(tmp,data)
    os.replace(tmp,path)

def prepare(root):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    fit=rows(F/'fit.jsonl')
    probes=rows(F/'data.jsonl')
    trace=rows(O/'queue01_C_fit/result/rollouts.jsonl')
    assert len(fit)==len(trace)==len(probes)==128
    checks=[]
    for x,p,r in zip(fit,probes,trace,strict=True):
        assert x['id']==p['id']==r['id']
        assert teacher(x,'D')==p['contexts']['evidence']
        assert teacher(x,'E')==p['contexts']['math']
        decision=plan(x,r['tokens'],engine().decode,'G')
        if decision:
            checks.append(dict(id=x['id'],**decision))
    assert checks and checks[0]['id']==fit[2]['id']
    dump(root/'replay.json',checks)
    for arm in ORDER:
        for short in (True,False):
            folder=root/(arm+('_short' if short else '_fit'))
            d=package(folder,arm,short)
            cfg=read(d/'bind.json')
            for k,source in {'learn.py':SRC/'night_learn.py','live.py':SRC.parent/'feedback21/live.py',
                             'corrections.py':SRC/'corrections.py'}.items():
                compile(source.read_text('utf8'),k,'exec')
                shutil.copyfile(source,d/k)
                cfg['sha'][k]=sha(d/k)
            cfg['uuid']=None
            dump(d/'bind.json',cfg)
            assert rows(d/'fit.jsonl')==fit[:4 if short else 128]
    dump(root/'config.json',dict(ids=[x['id'] for x in fit],dev=read(F/'manifest.json')['dev'],parent=PIN,
         arms=ORDER,ports=PINS,queue=sha(Path(__file__)),seed=42,lr=5e-5,updates=32,batch=4,
         console=False,ssh_flags=subprocess.CREATE_NO_WINDOW,api=0,created=time.time()))

def ready(port):
    ssh,_=gpu.transit(port)
    pm=PINS[port]
    reply=ssh(f"""set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{pm}"
test "$(sha256sum {REMOTE}/adapter_model.safetensors | cut -d' ' -f1)" = "{PIN}"
if test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 20500 && flock -n "$HOME/opsd-bupt/experiment-{pm}.lock" true; then echo available; else echo occupied; fi""")
    return reply.strip()=='available'

def when_available(port,limit):
    while time.time()<limit:
        try:
            if ready(port):
                return
        except RuntimeError as error:
            print(error,flush=True)
        time.sleep(12)
    raise TimeoutError(port)

def recover(port,name):
    ssh,_=gpu.transit(port)
    for _ in range(6):
        try:
            state=ssh(f'if test -e {gpu.FOLDER}/{name}/job.log; then echo attached; else echo absent; fi')
            if state.strip()=='absent':
                return False
            gpu.poll(port,name)
            return True
        except (RuntimeError,subprocess.TimeoutExpired) as error:
            print('reattach',name,error,flush=True)
            log=O/name/'progress.log'
            if log.exists() and 'DONE ' in log.read_text('utf8') and 'DONE 0' not in log.read_text('utf8'):
                raise
            time.sleep(20)
    raise RuntimeError('unconfirmed transfer '+name)

def execute(root,arm,short,port,number,prior=None):
    kind=arm+('_short' if short else '_fit')
    name=f'{root.name}_{kind}_{number:02}'
    job=O/name
    payload=root/'attempts'/name/'payload'
    shutil.copytree(root/kind/'payload',payload)
    cfg=read(payload/'bind.json')
    cfg['uuid']=PINS[port]
    dump(payload/'bind.json',cfg)
    assert cfg['sha']['corrections.py']==sha(SRC/'corrections.py')
    assert cfg['parent']==PIN and all(sha(payload/k)==v for k,v in cfg['sha'].items())
    if not short:
        assert read(prior/'verified.json')['steps']==1
        assert rows(prior/'payload/fit.jsonl')==rows(payload/'fit.jsonl')[:4]
    cmd=(f'env OPSD_EXPECTED_CARD={PINS[port]} PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 '
         f'OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 {gpu.PY} -B -u gpu.py {gpu.BASE} {REMOTE}')
    print(time.ctime(),port,name,flush=True)
    mark(root/f'{arm}.progress.json',dict(job=name,port=port,stage=kind,at=time.time()))
    try:
        gpu.launch(port,name,{k.name:k for k in payload.iterdir()},cmd)
    except (RuntimeError,subprocess.TimeoutExpired):
        if not recover(port,name):
            raise
    shutil.copytree(payload,job/'payload')
    proof=verify(job)
    assert proof['steps']==(1 if short else 32) and proof['arm']==arm
    assert proof['dev']==(4 if short else 140)
    trace=rows(job/'result/rollouts.jsonl')
    if short:
        if arm in 'FGH':
            assert proof['interventions']>0
            assert any(x['intervention']['accepted'] and x['intervention']['cut']>0 for x in trace)
    else:
        assert proof['step1']==read(prior/'verified.json')['step1']
        assert trace[:4]==rows(prior/'result/rollouts.jsonl')
        assert [v['prompt'] for v in trace]==[v['prompt'] for v in rows(O/'queue01_C_fit/result/rollouts.jsonl')]
    print('verified',name,proof['steps'],proof['interventions'],flush=True)
    return job

def work(root,port):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    lane=root/str(port)
    previous=O/'queue01/status.json' if port==21647 else D/'train03_full_formal/verified.json'
    deadline=read(root/'config.json')['created']+11*3600
    # A failed previous launch is handled after the remote GPU lock clears.
    while not previous.exists():
        if time.time()>deadline or all((root/(x+'.claim')).exists() for x in ORDER):
            dump(lane/'status.json',dict(remaining=False,waiting_for=str(previous)))
            return
        log=(O/'queue01_A_fit' if port==21647 else D/'train03_full_formal')/'progress.log'
        if log.exists() and 'DONE ' in log.read_text('utf8') and 'DONE 0' not in log.read_text('utf8'):
            break
        time.sleep(5)
    while time.time()<deadline:
        if all((root/(a+'.claim')).exists() for a in ORDER):
            break
        when_available(port,deadline)
        for arm in ORDER:
            try:
                with (root/(arm+'.claim')).open('x') as f:
                    print(port,file=f)
                break
            except FileExistsError:
                continue
        else:
            break
        prior=None
        try:
            for short in (True,False):
                for attempt in (1,2):
                    try:
                        when_available(port,deadline)
                        job=execute(root,arm,short,port,attempt,prior)
                        break
                    except (RuntimeError,subprocess.TimeoutExpired) as exc:
                        traceback.print_exc()
                        if attempt==2 or 'DONE ' in str(exc):
                            raise
                        time.sleep(20)
                if short:
                    prior=job
            mark(root/(arm+'.done.json'),dict(port=port,short=prior.name,job=job.name,at=time.time()))
        except Exception:
            mark(root/(arm+'.failed.json'),dict(port=port,error=traceback.format_exc(),at=time.time()))
            traceback.print_exc()
    dump(lane/'status.json',dict(finished=time.time()))
    live_train.idle(port,lane)

def launch(root):
    prepare(root)
    for port in PORTS:
        lane=root/str(port)
        lane.mkdir()
        with (lane/'run.log').open('xb') as f:
            proc=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m',__spec__.name,root.name,str(port)],
               creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        dump(lane/'worker.json',dict(pid=proc.pid,port=port,previous='CBA' if port==21647 else 'full420'))
    dump(root/'scheduled.json',dict(arms=ORDER,at=time.time()))

if __name__=='__main__':
    root=O/sys.argv[1]
    if len(sys.argv)==2:
        launch(root)
    else:
        work(root,int(sys.argv[2]))
