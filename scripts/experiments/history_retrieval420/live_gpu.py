"""BUPT isolated launch, reattachable progress and verified downloads."""
import hashlib,json,sys,time,tarfile,subprocess,ctypes,shutil
from pathlib import Path
from ..skill_evolution.transfer import call,opts,host
ROOT=Path('outputs/pa_opsd/live_harness_20261222_r1')
FOLDER='opsd-bupt/runs/'+ROOT.name
PY='$HOME/opsd-bupt/venv-official-opsd-cu128-20261209/bin/python'
BASE='$HOME/opsd-bupt/models/qwen2.5-7b-instruct-a09a354'
OLD='$HOME/opsd-bupt/runs/matched420_bupt_20261215_r1'
TARGET='8dee48a365b1e490e8b1df8cef340b9efdb66c2b8e66c793d671afcb41046008'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def read(path):return json.loads(path.read_text(encoding='utf8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines()]
def device(port):
    pin=(ROOT/f'access02/{port}.txt').read_text(encoding='utf8').splitlines()
    return next(s.split(',')[0] for s in pin if s.startswith('GPU-'))
def transit(port):
    args=opts+['-o','HostKeyAlias=[gpu.example.invalid]:21592']
    def ssh(cmd):return call('ssh',*args,'-p',str(port),host,cmd)
    def scp(src,dst):return call('scp',*args,'-q','-P',str(port),str(src),str(dst))
    return ssh,scp

def launch(port,name,files,cmd):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    ssh,scp=transit(port)
    uuid=device(port)
    out=ROOT/name
    out.mkdir()
    where=FOLDER+'/'+name
    pin=f'test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{uuid}"'
    config=dict(cmd=cmd,uuid=uuid,port=port,files={k:sha(v) for k,v in files.items()},hidden=True,flags=subprocess.CREATE_NO_WINDOW)
    dump(out/'config.json',config)
    script=f"""#!/bin/bash
set -eu
umask 077
export PYTHONPATH=$PWD:{OLD} HF_HUB_OFFLINE=1 AUTO_POWEROFF=0 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
trap 'code=$?; echo $code >exitcode; date -Is' EXIT
date -Is
{pin}
exec 8>"$HOME/opsd-bupt/experiment-{uuid}.lock"
flock -n 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 20500
test "$(sha256sum {OLD}/scripts/experiments/study_cards/plan_a/train.py|cut -d' ' -f1)" = 12d50cfa5f7e868dec43da67289a14b1fc8a85bc157964ad3a2602ed4234231b
{cmd}
tar -czf return.tgz result
sha256sum return.tgz >checksum
"""
    (out/'run.sh').write_text(script,encoding='utf8',newline='\n')
    with tarfile.open(out/'input.tgz','x:gz') as tar:
        for k,v in {**files,'run.sh':out/'run.sh'}.items():tar.add(v,arcname=k)
    ssh(f'set -eu; {pin}; umask 077; mkdir -p {FOLDER}; mkdir {where}')
    scp(out/'input.tgz',host+':'+where+'/input.tgz')
    print(ssh(f"set -eu; cd {where}; echo '{sha(out/'input.tgz')}  input.tgz' | sha256sum -c -; tar -xzf input.tgz; nohup bash run.sh > job.log 2>&1 </dev/null & echo $!"),flush=True)
    return poll(port,name)

def poll(port,name):
    ssh,scp=transit(port)
    out=ROOT/name
    where=FOLDER+'/'+name
    while True:
        try:
            msg=ssh(f'cd {where} && (tail -c 1200 job.log; echo; if test -f exitcode; then echo DONE $(cat exitcode); else echo waiting; fi)')
        except RuntimeError as e:
            print(e,flush=True);time.sleep(25);continue
        (out/'progress.log').write_text(msg,encoding='utf8')
        if 'DONE ' in msg.splitlines()[-1]:break
        time.sleep(12)
    (out/'remote.log').write_text(ssh(f'cd {where}; tail -c 24000 job.log'),encoding='utf8')
    if msg.splitlines()[-1]!='DONE 0':raise RuntimeError(msg)
    check=ssh(f'cd {where}; cat checksum').split()[0]
    scp(host+':'+where+'/return.tgz',out/'return.tgz')
    assert sha(out/'return.tgz')==check
    with tarfile.open(out/'return.tgz') as t:t.extractall(out,filter='data')
    dump(out/'transfer.json',dict(sha=check,port=port))
    print(name,check,flush=True)
    return out/'result'

def forward(port,arm,tag):
    path=ROOT/'fit420a'/('dev_'+arm+'.jsonl')
    for n in [4,140]:
        name=f'{tag}_{arm}_{n}'
        r=launch(port,name,{'forward.py':Path(__file__).with_name('live_forward.py'),'public.jsonl':path},
            f'{PY} -B -u forward.py {BASE} {OLD} {n} {TARGET}')
        y=rows(r/'answers.jsonl')
        assert len(y)==n and [x['id'] for x in y]==[x['id'] for x in rows(path)[:n]]
        assert all(x['length']<=192 and x['prompt']<32768 for x in y)
        dump(r.parent/'verified.json',dict(n=n,updates=0,empty=sum(not x['text'].strip() for x in y)))
if __name__=='__main__':forward(int(sys.argv[1]),sys.argv[2],sys.argv[3])
