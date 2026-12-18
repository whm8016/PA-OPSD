from pathlib import Path
import sys,subprocess as sp,ctypes,datetime,tarfile,os,time,re
from .transport import host,ssh,scp,PORT
from ..tutor_repair.task import read,write,digest
from .transport import CODE,OLD

def link(o,stage,op):
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    assert re.fullmatch('tutor_claims_[0-9]+_r[0-9]+',o.name) and re.fullmatch('cpu_(probe|full)[0-9][0-9]',stage)
    remote='opsd-bupt/runs/'+o.name+'/'+stage
    root=o.parent
    mode='probe' if 'probe' in stage else 'full'
    def log(*s):
        with (o/'cpu_access.log').open('a',encoding='utf8') as f:
            print(datetime.datetime.now().astimezone().isoformat(),stage,op,*s,file=f)
        print(*s,flush=True)
    pre='set -e; cd '+remote+'; '
    if op=='check':
        log(ssh('date -Is; free -h; nproc; grep -om1 amx_bf16 /proc/cpuinfo'))
        f=o/(stage+'.config.sha')
        assert not f.exists()
        scp(host+':opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform/adapter/adapter_config.json',str(f))
        assert digest(f)==digest(root/'grounded_opd_bupt_20261215_r1/uniform/adapter/adapter_config.json')
        log('CPU hidden SSH SCP verified',PORT)
        return
    if op=='launch':
        assert 'CPU hidden SSH SCP verified '+PORT in (o/'cpu_access.log').read_text('utf8')
        if mode=='full':assert read(o/'cpu_probe01/verified.json')['ok']
        free=int(ssh("awk '/MemAvailable/{print $2}' /proc/meminfo"))
        assert free>30000000
        assert not (o/stage).exists() and not (o/(stage+'.launch.json')).exists()
        paths={'start':'grounded_opd_bupt_20261215_r1/uniform/adapter',
               'live':'tutor_repair_20261216_r1/fit01/result/live3','fixed':'tutor_repair_20261216_r1/fit01/result/fixed3'}
        param=o/'cpu_input.json'
        cfg=dict(data=digest(o/'cross01/admit.jsonl'),arms={k:dict(path=v,sha=digest(root/v/'adapter_model.safetensors'),config=digest(root/v/'adapter_config.json')) for k,v in paths.items()})
        if stage in ('cpu_probe02','cpu_probe03'):
            fit=read(o/'fit01/verified.json')
            assert fit['ok'] and fit['interrupted']
            cfg['arms']={'start':cfg['arms']['start']}
            for tag in ['random3','live1','live3','fixed3','ce3']:
                v=o.name+'/fit01/result/'+tag
                rec=next(x for x in fit['receipts'] if x['tag']==tag)
                cfg['arms'][tag]=dict(path=v,sha=rec['sha'],config=digest(root/v/'adapter_config.json'))
            param=o/'cpu_restore_input.json'
        if not param.exists():write(param,cfg)
        assert read(param)==cfg
        bundle=o/(stage+'.tgz')
        aux=root/'number_cause_20261216_r1/packet'
        assert digest(aux/'provenance.py')==digest(CODE.parent/'action_distillation/provenance.py')
        with tarfile.open(bundle,'x:gz') as t:
            for path in [CODE/'cpu_read.py',CODE/'blocks.py',OLD/'task.py',o/'cross01/admit.jsonl',aux/'provenance.py',aux/'base_verification.json']:
                t.add(path,arcname=path.name)
            t.add(param,arcname='input.json')
        ssh('set -e; mkdir -p opsd-bupt/runs/'+o.name+'; mkdir '+remote)
        scp(str(bundle),host+':'+remote+'/packet.tgz')
        log(ssh(pre+'echo "'+digest(bundle)+'  packet.tgz"|sha256sum -c -; tar xzf packet.tgz'))
        env="export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1; "
        pid=ssh(pre+env+"nohup bash -c 'date -Is; nice -n 16 $HOME/opsd-bupt/venv-official-opsd-cu128-20261209/bin/python -u cpu_read.py "+mode+"; rc=$?; date -Is; echo $rc >exitcode' >run.log 2>&1 </dev/null & echo $!").strip()
        assert pid.isdigit()
        write(o/(stage+'.launch.json'),dict(pid=pid,remote=remote,hash=digest(bundle),port=int(PORT)))
        log(pid)
        return
    if op in ['watch','status']:
        pid=read(o/(stage+'.launch.json'))['pid']
        assert pid.isdigit()
        while True:
            s=ssh(pre+'date -Is; ps -p '+pid+' -o pid,etime,comm || true; tail -c 380 run.log; if test -e exitcode; then echo END $(cat exitcode); fi')
            log(s)
            if op=='status' or 'END ' in s:return
            time.sleep(60)
    if op=='get':
        dst=o/(stage+'.tar')
        assert not dst.exists()
        h=ssh(pre+'test -f exitcode; test -f return.tar || tar cf return.tar run.log exitcode $(if test -d result; then echo result; fi); sha256sum return.tar').split()[0]
        scp(host+':'+remote+'/return.tar',str(dst))
        assert h==digest(dst)
        (o/stage).mkdir()
        with tarfile.open(dst) as t:t.extractall(o/stage,filter='data')
        log('returned',h)
        return
    raise ValueError(op)

if __name__=='__main__':
    if sys.argv[1]=='hidden':
        p=sp.run([sys.executable,'-X','utf8','-u','-m','scripts.experiments.tutor_claims.cpu_link',*sys.argv[2:]],
            creationflags=sp.CREATE_NO_WINDOW,capture_output=True)
        print((p.stdout+p.stderr).decode('utf8','replace')[-900:])
        sys.exit(p.returncode)
    link(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
