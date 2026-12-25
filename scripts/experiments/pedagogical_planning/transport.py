"""Reuse the reviewed Windows hidden transport, pin host and require both existing GPU locks."""
from .common import *
from .cohort import PRE
import ctypes,subprocess as sp,sys,time
os.environ['TUTOR_CLAIMS_PORT']='21647'
from ..study_cards.math_teacher import access as remote,ship
from ..skill_evolution import transfer
from ..tutor_claims import transport as transport
WHERE='opsd-bupt/runs/pedagogical_planning/'+NEW.name
ship.WHERE=remote.WHERE=WHERE
OLD=F/'teach_full01/payload'
def approved():
    s=load(OLD/'spec.json')['fixed']
    v=load(pin('decision_accept01'))
    assert v['passed'] and v['adapter']==s['adapter'] and s['base']['tokenizer.json']==sha(TOKENIZER)
    assert sha(OLD/'old.tgz')==s['files']['old.tgz'] and s['cfg']==sha(ORIGINAL/'adapter/adapter_config.json')
    return s
def snapshot(out):
    assert os.name=='nt' and not ctypes.windll.kernel32.GetConsoleWindow()
    assert int(sp.CREATE_NO_WINDOW)>0 and 'CREATE_NO_WINDOW' in read(Path(transfer.__file__))
    src=(remote,ship,transfer,transport)
    for f in src:shutil.copyfile(f.__file__,out/('transport_'+f.__name__.split('.')[-1]+'.py'))
    return {m.__name__:sha(Path(m.__file__)) for m in src}
def check(out):
    source=snapshot(out);s=approved();ready=load(F/'teach_access08/ready.json')
    assert ready['uuid']==remote.GPU and ready['base']==s['base'] and ready['transfer']==sha(Path(transfer.__file__))
    dest=WHERE+'/'+out.name
    dump(out/'samples.jsonl',[dict(device=remote.GPU,purpose='roundtrip only',updates=0)])
    path='$HOME/opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform/adapter'
    answer=remote.ssh(remote.identity()+f"""mkdir -p {WHERE};mkdir {dest}; date -Is;df -Ph {WHERE};nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
lslocks -n -o PID,COMMAND,PATH | grep -E 'opsd|gpu' || true
cd {path};sha256sum adapter_model.safetensors adapter_config.json; cd {remote.MODEL}; sha256sum tokenizer.json""")
    assert s['adapter'] in answer and s['cfg'] in answer and s['base']['tokenizer.json'] in answer
    text(out/'remote.txt',answer)
    remote.scp(str(out/'config.json'),remote.host+':'+dest+'/echo.json')
    remote.scp(remote.host+':'+dest+'/echo.json',str(out/'echo.json'))
    assert sha(out/'echo.json')==sha(out/'config.json')
    receipt=dict(script=sha(HERE/'transport.py'),dependencies=source,echo=True,no_console=True,windows=int(sp.CREATE_NO_WINDOW),
            gpu=remote.GPU,port=remote.PORT,adapter=s['adapter'],base=s['base'],api=0,updates=0,network_only=True)
    write(out/'verified.json',receipt);print('hidden round trip',answer[:230])
def queue(out):
    z=remote.ssh(remote.identity()+"""date -Is; nvidia-smi --query-gpu=uuid,name,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
command -v squeue >/dev/null && squeue -h -u "$(id -un)" -o "%i %T" || true
command -v atq >/dev/null && atq || true
lslocks -n -o PID,COMMAND,PATH | grep -E 'opsd|gpu' || true
df -Ph "$HOME/opsd-bupt"
""")
    text(out/'queue_before.txt',z)
    print(z[:330],flush=True)
def available(out):
    # Synchronous wait inside this one active run, no detached scheduler.
    start=time.monotonic()
    script=remote.identity()+"""if test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" &&
       test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 21400 &&
       flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218.lock" true &&
       flock -n "$HOME/opsd-bupt/experiment-gpu.lock" true; then echo FREE; else echo BUSY; fi"""
    with (out/'queue.jsonl').open('x',encoding='utf8') as f:
        while time.monotonic()-start<2400:
            status=remote.ssh(script).strip()
            assert status in ('BUSY','FREE')
            print(json.dumps(dict(status=status,time=now())),file=f,flush=True)
            if status=='FREE':return
            time.sleep(16)
    raise TimeoutError('occupied; no job sent')
def launch(out,access,panel,gate=None):
    z=load(pin(access,root=NEW))
    assert z['script']==sha(HERE/'transport.py') and z['dependencies']==snapshot(out)
    assert z['gpu']==remote.GPU and z['no_console'] and z['echo']
    info=load(pin(panel,root=NEW));samples=rows(pin(panel,'samples.jsonl',NEW))
    assert info['plan']==sha(PRE) and info['n']==len(samples)>0 and info['worker']==sha(out/'code/worker.py')
    if info['split']=='dev':
        pilot=load(pin(gate,root=NEW))
        assert pilot['checked'] and pilot['split']=='train' and pilot['worker']==info['worker'] and pilot['mode']==info['mode']
        assert pilot['design']==info['design']
    else:assert info['split']=='train'
    taskfile=pin(panel,'tasks.jsonl',NEW)
    assert sha(taskfile)==info['tasks']
    p=out/'payload';p.mkdir()
    shutil.copyfile(taskfile,p/'tasks.jsonl')
    shutil.copyfile(out/'code/worker.py',p/'worker.py')
    worker='worker.py'
    if info['mode']=='turn':
        assert info['extension']=='multi_turn'
        worker='turn_worker.py'
        assert info['design']['turn_worker']==sha(out/'code'/worker)
        shutil.copyfile(out/'code'/worker,p/worker)
    shutil.copyfile(OLD/'old.tgz',p/'old.tgz')
    shutil.copyfile(pin(panel,'samples.jsonl',NEW),out/'samples.jsonl')
    s=approved()
    files={f.name:sha(f) for f in p.iterdir()}
    spec=dict(orders=info['unique'],panel=panel,source=sha(pin(panel,root=NEW)),mode=info['mode'],split=info['split'],
       adapter=s['adapter'],cfg=s['cfg'],base=s['base'],seed=1218,files=files,api=0,updates=0,training=False,limit=32768,gate=gate)
    write(p/'spec.json',spec)
    queue(out)
    available(out)
    command='flock -n -E 96 "$HOME/opsd-bupt/experiment-gpu.lock" '+remote.PY+' -B -u '+worker+' '+remote.MODEL
    timeout=2400
    dest=ship.launch(out,p,command,timeout)
    ship.collect(out,dest,timeout)
    ret=load(out/'returned.json')
    assert ret['exit']==0 and ret['archive']==sha(out/'return.tar')
    assert all(sha(out/k)==v for k,v in ret['files'].items())
    stat=remote.ssh(remote.identity()+"nvidia-smi --query-compute-apps=pid,used_memory --format=csv; lslocks -n -o PID,COMMAND,PATH | grep -E 'opsd|gpu' || true")
    text(out/'queue_after.txt',stat)
    write(out/'verified.json',dict(spec=sha(p/'spec.json'),panel=panel,mode=info['mode'],split=info['split'],api=0,updates=0,
          hashes=ret['files'],archive=ret['archive'],device=remote.GPU,worker=sha(p/'worker.py')))
def run(out,mode,*args):{'check':check,'launch':launch}[mode](out,*args)
