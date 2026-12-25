"""Verify each returned file and ensure no other local or remote GPU work is queued before a reminder."""
from ..v4_opsd128.dispatch import *
from ..sft_foundation23 import idlecheck
from ..tutor_loss20 import idle
def main(out,port,lanes):
    root,uuid=init(out,port)
    assert port in (21592,21647)
    completed={}
    for lane in lanes:
        f=root/lane
        code=(f/'exit.txt').read_text().strip()
        conf=read(f/'plan.json')
        if code=='0':
            assert conf==read(f/'verified.json')
            completed[lane]=sha(f/'verified.json')
        else:
            assert code=='1' and lane=='lane'+str(port)
            replacement=('A' if port==21592 else 'R')+'_full03_gpu'
            prev=root/replacement.replace('03_gpu','01_gpu')
            assert read(prev/'failure_recovery.json')['proof']==sha(root/replacement/'verified.json')
            assert read(root/replacement/'origin.json')['hash']==sha(prev/'input.tgz')
            completed[lane]=dict(exit=1,recovered=replacement,proof=sha(root/replacement/'verified.json'))
        assert conf['port']==str(port)
    for plan in root.glob('lane*/plan.json'):
        c=read(plan)
        if c['port']==str(port):assert plan.parent.name in completed
    idlecheck.R=root
    archives=idlecheck.archives(port)
    verified={}
    for k in archives:
        job=root/k
        assert k.endswith('_gpu')
        if archives[k].get('failed'):
            verified[k]='replacement checked'
        elif (job/'verified.json').exists():
            proof=read(job/'verified.json')
            assert proof==read(root/k[:-4]/'verified.json')
            assert proof['parent']==V4_SHA and proof['teacher_unchanged'] and proof['reloaded']
            assert all(sha(job/'result'/f)==h for f,h in proof['artifacts'].items())
            verified[k]=(proof['steps'],proof['n'])
        else:raise RuntimeError(k)
    must='EAB' if port==21592 else 'HR'
    for arm in must:
        for mode in ('short','full'):
            assert any(k.startswith(arm+'_'+mode) and verified[k]==((1,4) if mode=='short' else (32,140)) for k in verified)
    dump(out/'artifacts.json',dict(verified=verified,lanes=completed,archives=archives,source=sha(Path(__file__))))
    ssh,_=gpu.transit(port)
    cmd=f"""set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{uuid}"
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
ps -u "$(id -un)" -o comm= | grep -E '^(python[0-9.]*|flock|accelerate|torchrun|sbatch|srun|sleep|nohup|tmux|queue|screen)$' || true
flock -n "$HOME/opsd-bupt/experiment-{uuid}.lock" true || echo locked
if command -v squeue >/dev/null; then squeue -h -u "$(id -un)" -o '%i %T' || echo check-scheduler; fi
if command -v atq >/dev/null; then atq || echo check-atq; fi"""
    logs=[]
    for j in range(2):
        if j:time.sleep(12)
        logs.append(dict(at=time.time(),check=ssh(cmd).strip()))
    ok=all(len(u.splitlines())==1 and u.split(',')[0]==uuid and int(u.split(',')[1])<800 and int(u.split(',')[2])==0 for u in (x['check'] for x in logs))
    dump(out/'status.json',dict(port=port,logs=logs,idle=ok,released=False))
    print(port,ok,logs,flush=True)
    if ok and not any(read(f)['port']==port for f in root.glob('idle*/requested.json')):
        idle.PORT=port
        idle.notify(out)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
