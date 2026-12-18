from pathlib import Path
import sys,time,datetime,ctypes,re,subprocess as sp,tarfile
from ...skill_evolution.transfer import host,ssh,scp,sha,opts
from ...tutor_repair.task import read,write,add
HERE=Path(__file__).parent
def poll(command):
    """A small read of an already launched job must not inherit SCP's 600s timeout."""
    assert 'tail -c' in command and 'kill -0' in command and 'nohup' not in command
    p=sp.run(['ssh',*opts,'-p','21592',host,command],creationflags=sp.CREATE_NO_WINDOW,
             capture_output=True,timeout=60)
    if p.returncode:raise RuntimeError('SSH read failed',p.returncode)
    return p.stdout.decode('utf8','replace')
def run(out,op):
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    # This isolated Windows transport process must detect a silent, broken connection.
    opts.extend(['-o','ServerAliveInterval=12','-o','ServerAliveCountMax=3'])
    root=out.parent;stage=out.name
    assert root.name=='evidence_gate_20261216_r1' and re.fullmatch('(check|fit|smoke|full|factor)[0-9]{2}',stage)
    full=stage.startswith('full')
    probe=stage.startswith('factor')
    assert read(root/'access01/checked.json')['port']==21592
    dst='opsd-bupt/runs/'+root.name+'/'+stage
    def cmd(c):
        for attempt in range(5):
            try:
                v=(poll(c) if 'tail -c' in c else ssh(c)).strip()
                break
            except (RuntimeError,sp.TimeoutExpired) as exc:
                add(root/'access.jsonl',dict(at=datetime.datetime.now().astimezone().isoformat(),
                    stage=stage,op=op,error=type(exc).__name__,attempt=attempt+1))
                if attempt==4 or not ('tail -c' in c or c.startswith('set -e; hostname; nvidia-smi')):raise
                time.sleep(10)
        add(root/'access.jsonl',dict(at=datetime.datetime.now().astimezone().isoformat(),stage=stage,op=op,msg=v[-1400:]))
        return v
    prefix='set -e; cd '+dst+'; '
    assert op in ('start','watch','status','check','idle','confirm')
    if op=='confirm':
        assert not (out/'launch.json').exists()
        snap=cmd(prefix+"sha256sum packet.tgz; if test -e run.log || test -e result || test -e exitcode; then echo STARTED; else echo NO_START; fi; nvidia-smi --query-compute-apps=pid --format=csv,noheader")
        assert snap.split()[0]==sha(out/'packet.tgz')
        write(out/'confirm.json',dict(remote=snap,started='NO_START' not in snap))
        return
    if op=='check':
        out.mkdir()
        assert cmd('set -e; kill -0 $$; printf POLL_OK | tail -c 7')=='POLL_OK'
        info=cmd('hostname; date -Is; nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv; ps -u "$USER" -o pid,etime,args | grep -E "bash .*run.sh|python .*[.]py" | grep -v grep | cut -c1-140 || true')
        f=out/'adapter_config.json'
        scp(host+':opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform/adapter/adapter_config.json',str(f))
        assert sha(f)==read(root/'access01/checked.json')['config']
        weights=cmd('cd opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform/adapter && sha256sum adapter_model.safetensors adapter_config.json')
        meta=read(root.parent/'citation_value_20261216_r1/probe_panel01/manifest.json')['models']['uniform']
        assert [x.split()[0] for x in weights.splitlines()]==[meta['sha'],meta['cfg']]
        if (root/'full_panel01/manifest.json').exists():
            for name,m in read(root/'full_panel01/manifest.json')['models'].items():
                vals=cmd('cd opsd-bupt/runs/'+root.name+'/fit01/result/'+name+' && sha256sum adapter_model.safetensors adapter_config.json')
                assert [x.split()[0] for x in vals.splitlines()]==[m['sha'],m['cfg']]
        write(out/'verified.json',dict(info=info,sha=sha(f),hidden=True,port=21592))
        return
    if op=='start':
        assert read(root/'check01/verified.json')['hidden'] and not stage.startswith('check')
        if stage.startswith('fit'):
            receipt=read(root/'audit_smoke01/verified.json')
            assert receipt['ok'] and receipt['code']==sha(HERE/'learn.py') and receipt['panel']==sha(root/'panel01/manifest.json')
        out.mkdir()
        panel=root/('factor_panel01' if probe else 'panel01')
        if probe:assert read(root/'check05/verified.json')['hidden']
        if full:
            assert read(root/'check03/verified.json')['hidden']
            panel=root/'full_panel01'
        pkg=out/'packet.tgz';old=HERE.parents[1]/'tutor_repair'
        assert sha(old/'runner.py')=='d4f67bea812639d318983c3a2c6b3e253f46e8e1d37e8f8a10784cc9c1694634'
        assert sha(old/'task.py')=='e7f458e35c312120ac0dfe5d4f565e931defabbba748aafc734f8a61e3d92c33'
        text=(old/'runner.py').read_text('utf8').split('def prefix(')[0]
        text=text.replace('lr=2e-5,','lr=m.get("lr",0),').replace('batch=4,','generation_batch=4,').replace('views=2,','views=2,').replace('prefix=56,','prefix="common",')
        if full:
            text=text.replace('views=2,','views=1,').replace('prefix="common",','prefix=0,')
        else:
            text=text.replace('dev=192,','dev=16,').replace('views=2,','views=4,').replace('prefix="common",','prefix=3,')
        if probe:
            text=text.replace("prefix=3,", "prefix=0,").replace("generation_batch=4,","generation_batch=8,")
        elif not full:
            text=text.replace("prefix=3,", "prefix=3, joint_batch=8,")
        (out/'engine.py').write_text(text,'utf8',newline='\n')
        shell=(HERE/'run.sh').read_text('utf8')
        if probe:shell=shell.replace('learn.py','intervene.py')
        if full:shell=shell.replace('learn.py','complete.py')
        (out/'run.sh').write_text(shell,'utf8',newline='\n')
        with tarfile.open(pkg,'x:gz') as tar:
            for f in [out/'engine.py',old/'task.py',out/'run.sh',HERE/('complete.py' if full else 'intervene.py' if probe else 'learn.py')]:
                tar.add(f,arcname=f.name)
            tar.add(root/('全文预案.md' if full else '诊断与策略.md' if probe else '预案.md'),arcname='plan.md')
            for f in panel.glob('*.json*'):tar.add(f,arcname='panel/'+f.name)
        cmd('set -e; mkdir -p opsd-bupt/runs/'+root.name+'; mkdir '+dst)
        scp(str(pkg),host+':'+dst+'/packet.tgz')
        cmd(prefix+"echo '"+sha(pkg)+"  packet.tgz'|sha256sum -c -; tar xzf packet.tgz; bash -n run.sh")
        if op=="start":
            for _ in range(150):
                info=cmd('set -e; hostname; nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; nvidia-smi --query-compute-apps=pid --format=csv,noheader; pgrep -u "$(id -u)" -f "^bash ([^ ]*/)?run[.]sh( |$)" || true').splitlines()
                assert info[0]=='n1'
                if len(info)==2 and int(info[1])>23000:break
                time.sleep(10)
            else:raise TimeoutError('GPU still occupied, no launch')
        pid=cmd(prefix+'test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 23000; test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; test ! -e run.log; ! pgrep -u "$(id -u)" -f "^bash ([^ ]*/)?run[.]sh( |$)" >/dev/null || exit 8; nohup bash run.sh '+stage+' >run.log 2>&1 </dev/null & echo $!')
        assert pid.isdigit()
        write(out/'launch.json',dict(pid=pid,dest=dst,sha=sha(pkg)))
    if op in ('start','watch','status'):
        pid=read(out/'launch.json')['pid']
        while True:
            s=cmd(prefix+'tail -c 720 run.log; echo; if test -e exitcode; then echo END $(cat exitcode); elif kill -0 '+pid+' 2>/dev/null; then echo LIVE; else echo MISSING; fi')
            if op=='status' or not s.endswith('LIVE'):break
            time.sleep(12)
        if op=='status':return
        assert 'END ' in s
        arc=out/'return.tar'
        assert not arc.exists()
        h=cmd(prefix+"tar -cf return.tar run.log exitcode $(test ! -d result || echo result); sha256sum return.tar").split()[0]
        scp(host+':'+dst+'/return.tar',str(arc))
        assert sha(arc)==h
        with tarfile.open(arc) as a:a.extractall(out,filter='data')
        write(out/'returned.json',dict(sha=h,rc=(out/'exitcode').read_text().strip()))
    if op=='idle':
        cmd('hostname; date -Is; nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv; ps -u "$USER" -o pid,etime,args | grep -E "python.*(train|runner|capture|step|generate|evaluate)|bash .*run.sh" | grep -v grep || true')
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        log=Path(sys.argv[2]+'.'+sys.argv[3]+'.worker.log')
        if log.exists():log=log.with_name(log.stem+'.'+str(time.time_ns())+'.log')
        with log.open('x',encoding='utf8') as f:
            sys.exit(sp.run([sys.executable,'-X','utf8','-u','-m',__spec__.name,*sys.argv[2:]],creationflags=sp.CREATE_NO_WINDOW,stdout=f,stderr=sp.STDOUT).returncode)
    run(Path(sys.argv[1]),sys.argv[2])
