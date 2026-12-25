"""One job, one blocking filesystem lock. No daemon, reservation service, job resubmission or preemption."""
from .common import *
from . import transport as tr
from .transport import remote,ship,WHERE,PRE,OLD
import tarfile
def check(out):
    tr.check(out)
    dest=WHERE+'/'+out.name
    result=remote.ssh(remote.identity()+f"""cd {dest}; command -v flock; command -v timeout
    (exec 8>rehearse.1; exec 9>rehearse.2; flock -w 5 8; flock -n 9
     if flock -n rehearse.2 true; then exit 1; fi)
    flock -n rehearse.1 true; flock -n rehearse.2 true; echo mutually-exclusive""")
    assert 'mutually-exclusive' in result
    write(out/'lock_probe.json',dict(exclusive=True,permission='one-off',code=sha(__file__),transport=sha(tr.__file__)))
    print('lock smoke only',result)
def send(out,payload,worker):
    assert worker in ('worker.py','turn_worker.py')
    dest=WHERE+'/'+out.name
    assert re.fullmatch('[a-z0-9_]+',out.name)
    cmd=remote.PY+' -B -u '+worker+' '+remote.MODEL
    script="""#!/usr/bin/env bash
set -euo pipefail
umask 077
export AUTO_POWEROFF=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONUTF8=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
date -Is
echo 'waiting for shared lock'
exec 9>"$HOME/opsd-bupt/runs/.math_teacher_1218.lock"
flock -w 2400 9 || { echo 97 >exitcode; exit 97; }
exec 8>"$HOME/opsd-bupt/experiment-gpu.lock"
flock -n 8 || { echo 96 >exitcode; exit 96; }
date -Is
echo 'acquired both shared locks'
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
test "$gpu" = '"""+remote.GPU+"""' || { echo 95 >exitcode; exit 95; }
nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv
if test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -le 21400 ; then echo 98 >exitcode; exit 98; fi
rc=0
timeout -k 30s 2400s """+cmd+""" || rc=$?
printf '%s\\n' "$rc" > code.txt
if test -d result; then
  find result -type f -print0 | sort -z | xargs -0 sha256sum > result.sha
  tar -cf return.tar result result.sha code.txt
  sha256sum return.tar > return.sha
fi
mv code.txt exitcode
"""
    text(payload/'launch.sh',script)
    tar=out/'send.tgz'
    with tarfile.open(tar,'x:gz') as archive:
        for f in sorted(payload.iterdir()):
            assert f.is_file()
            archive.add(f,arcname=f.name)
    print(remote.ssh(remote.identity()+f"""mkdir {dest}; date -Is; df -Ph {dest}
       lslocks -n -o PID,COMMAND,PATH | grep -E 'opsd|gpu' || true"""),flush=True)
    remote.scp(str(tar),remote.host+':'+dest+'/send.tgz')
    ans=remote.ssh(remote.identity()+f"""cd {dest}
    echo '{sha(tar)}  send.tgz' | sha256sum -c -
    tar xzf send.tgz
    bash -n launch.sh
    nohup bash launch.sh >run.log 2>&1 </dev/null & pid=$!
    echo "$pid" >pid
    echo "$pid" """)
    print(ans,flush=True)
    write(out/'launched.json',dict(remote=dest,sha=sha(tar),receipt=ans,command=cmd,timeout=2400,wait=2400))
    return dest
def launch(out,access,panel,gate=None):
    z=load(pin(access,root=NEW));lock=load(pin(access,'lock_probe.json',NEW))
    assert lock['exclusive'] and lock['code']==sha(__file__)==sha(out/'code/locked.py')
    assert z['script']==lock['transport']==sha(tr.__file__) and z['dependencies']==tr.snapshot(out)
    assert z['gpu']==remote.GPU and z['no_console'] and z['echo']
    info=load(pin(panel,root=NEW));samples=rows(pin(panel,'samples.jsonl',NEW))
    assert info['plan']==sha(PRE) and info['n']==len(samples)>0 and info['worker']==sha(out/'code/worker.py')
    assert info['mode'] in ('speech','math','turn','plan')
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
    s=tr.approved()
    files={f.name:sha(f) for f in p.iterdir()}
    spec=dict(orders=info['unique'],panel=panel,source=sha(pin(panel,root=NEW)),mode=info['mode'],split=info['split'],
       adapter=s['adapter'],cfg=s['cfg'],base=s['base'],seed=1218,files=files,api=0,updates=0,training=False,limit=32768,gate=gate)
    write(p/'spec.json',spec)
    tr.queue(out)
    dest=send(out,p,worker)
    ship.collect(out,dest,4800)
    ret=load(out/'returned.json')
    assert ret['exit']==0 and ret['archive']==sha(out/'return.tar')
    assert all(sha(out/k)==v for k,v in ret['files'].items())
    assert 'acquired both shared locks' in read(out/'remote.run.log')
    stat=remote.ssh(remote.identity()+"nvidia-smi --query-compute-apps=pid,used_memory --format=csv; lslocks -n -o PID,COMMAND,PATH | grep -E 'opsd|gpu' || true")
    text(out/'queue_after.txt',stat)
    write(out/'verified.json',dict(spec=sha(p/'spec.json'),panel=panel,mode=info['mode'],split=info['split'],api=0,updates=0,
          hashes=ret['files'],archive=ret['archive'],device=remote.GPU,worker=sha(p/'worker.py')))
def run(out,mode,*args):{'check':check,'launch':launch}[mode](out,*args)
