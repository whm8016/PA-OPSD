from pathlib import Path
import sys,time,datetime,ctypes,re,subprocess as sp,tarfile
from ..skill_evolution.transfer import host,ssh,scp,sha
from ..tutor_repair.task import read,write,add
HERE=Path(__file__).parent
def run(out,op):
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    root=out.parent;stage=out.name
    assert op in ['check','start','queued','watch','status','idle'] and stage.startswith(('check','fit'))
    assert root.name=='tutor_reflect_20261217_r1' and re.fullmatch('(short|check|fit|probe|cycle|read)[0-9]{2}',stage)
    from ..skill_evolution.transfer import opts
    opts.extend(['-o','ServerAliveInterval=12','-o','ServerAliveCountMax=3'])
    assert read(root/'access01/checked.json')['port']==21592 and host.endswith('@10.160.17.102')
    prior=root.parent/'tutor_transfer_20261216_r1'
    dst='opsd-bupt/runs/'+root.name+'/'+stage
    def cmd(c):
        for attempt in range(5):
            try:
                v=ssh(c).strip()
                break
            except RuntimeError:
                if attempt==4 or not ('tail -c' in c or c.startswith('nvidia-smi --query-gpu=uuid')):raise
                time.sleep(10)
        add(root/'access.jsonl',dict(at=datetime.datetime.now().astimezone().isoformat(),stage=stage,op=op,msg=v[-1400:]))
        return v
    prefix='set -e; cd '+dst+'; '
    if op=='check':
        out.mkdir()
        info=cmd('date -Is; nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv')
        f=out/'adapter_config.json'
        scp(host+':opsd-bupt/runs/tutor_transfer_20261216_r1/phase03/result/live/adapter_config.json',str(f))
        assert sha(f)==read(root.parent/'tutor_inheritance_20261216_r1/probe02_in/manifest.json')['config']
        write(out/'passed.json',dict(hidden=True,info=info,config=sha(f)))
        print(info)
    if op in ('start','series','advance'):
        assert read(root/'check01/passed.json')['hidden']
        out.mkdir()
        panel=root/(stage+'_in')
        assert (panel/'manifest.json').is_file()
        pkg=out/'packet.tgz';old=HERE.parent/'tutor_repair'
        assert sha(old/'runner.py')=='d4f67bea812639d318983c3a2c6b3e253f46e8e1d37e8f8a10784cc9c1694634'
        assert sha(old/'task.py')=='e7f458e35c312120ac0dfe5d4f565e931defabbba748aafc734f8a61e3d92c33'
        path=prior/'phase01'
        learn=HERE.parent/'tutor_transfer'/'learn.py'
        assert sha(learn)=='492b1a56f241547dc4738fa8cb36ee4c575a09932358dabd8340117094c2af40'
        assert sha(path/'engine.py')==read(path/'result/config.json')['code'][0]
        (out/'engine.py').write_bytes((path/'engine.py').read_bytes())
        training=stage in ('fit04','fit05')
        worker,plan=('learn.py','训练计划.md') if training else ('worker.py','准入.md')
        if training:(out/'objective.py').write_bytes((HERE/'objective.py').read_bytes())
        (out/'worker.py').write_bytes((HERE/worker).read_bytes())
        with tarfile.open(pkg,'x:gz') as tar:
            runner=HERE/('training.sh' if training else 'run.sh')
            tar.add(runner,arcname='run.sh')
            for f in [out/'engine.py',old/'task.py',learn,out/'worker.py']:
                tar.add(f,arcname=f.name)
            if training:tar.add(out/'objective.py',arcname='objective.py')
            if op in ('series','advance'):
                assert stage in ('cycle01','cycle02','cycle03')
                assert (stage=='cycle01')==(op=='series')
                assert sha(out/'worker.py')==sha(root/'short02/worker.py')
                (out/'session.py').write_bytes((HERE/'session.py').read_bytes())
                tar.add(out/'session.py',arcname='session.py')
            tar.add(root/plan,arcname='plan.md')
            manifest=read(panel/'manifest.json')
            assert sha(root/plan)==manifest['plan']
            assert all(sha(out/f)==h for f,h in manifest['code'].items())
            tar.add(panel/'manifest.json',arcname='panel/manifest.json')
            for name,h in manifest['files'].items():
                assert Path(name).name==name and sha(panel/name)==h
                tar.add(panel/name,arcname='panel/'+name)
        cmd('set -e; mkdir -p opsd-bupt/runs/'+root.name+'; mkdir '+dst)
        scp(str(pkg),host+':'+dst+'/packet.tgz')
        cmd(prefix+"echo '"+sha(pkg)+"  packet.tgz'|sha256sum -c -; tar xzf packet.tgz; bash -n run.sh")
    if op=='advance':
        first=root/'cycle01'
        pid=read(first/'launch.json')['pid']
        assert sha(out/'session.py')==sha(first/'session.py')
        assert sha(out/'worker.py')==sha(first/'worker.py') and pid.isdigit()
        cmd(prefix+'kill -0 '+pid+'; test ! -f ../cycle01/series_exitcode; test ! -e run.log; touch run.log; echo '+sha(panel/'manifest.json')+' > ready.tmp; mv ready.tmp accepted')
        write(out/'launch.json',dict(pid=pid,dest=dst,sha=sha(pkg),resident=True))
    if op in ('start','queued','series'):
        if op=='queued':
            assert not (out/'launch.json').exists() and not (out/'returned.json').exists()
            pkg=out/'packet.tgz'
            assert cmd(prefix+"test ! -e run.log; test ! -e exitcode; sha256sum packet.tgz").split()[0]==sha(pkg)
        for _ in range(1080):
            state=cmd("nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits; nvidia-smi --query-compute-apps=pid --format=csv,noheader; pgrep -u $(id -u) -f '^bash (./)?run[.]sh ' || true").splitlines()
            assert state[0].split(',')[0]==read(root/'access01/checked.json')['uuid']
            if len(state)==1 and int(state[0].split(',')[1])>23000:break
            time.sleep(10)
        else:raise RuntimeError('GPU still in use')
        arg=' resident' if op=='series' else ''
        pid=cmd(prefix+'test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 23000; test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; test ! -e run.log; nohup flock ../serial.lock bash run.sh '+stage+arg+' >run.log 2>&1 </dev/null & echo $!')
        assert pid.isdigit()
        write(out/'launch.json',dict(pid=pid,dest=dst,sha=sha(pkg)))
    if op in ('start','queued','watch','status','series','advance'):
        pid=read(out/'launch.json')['pid']
        while True:
            s=cmd(prefix+'tail -c 720 run.log; echo; if test -e exitcode; then echo END $(cat exitcode); elif kill -0 '+pid+' 2>/dev/null; then echo LIVE; else echo MISSING; fi')
            if op=='status' or not s.endswith('LIVE'):break
            time.sleep(12)
        if op=='status':return
        assert 'END ' in s
        arc=out/'return.tar'
        assert not arc.exists()
        h=cmd(prefix+"tar --exclude='*.safetensors' --exclude='*.pt' -cf return.tar run.log exitcode $(test ! -d result || echo result); sha256sum return.tar").split()[0]
        scp(host+':'+dst+'/return.tar',str(arc))
        assert sha(arc)==h
        with tarfile.open(arc) as a:a.extractall(out,filter='data')
        if (out/'exitcode').read_text().strip()=='0':
            for tag in read(root/(stage+'_in')/'manifest.json')['arms']:
                assert tag in ['generic','skill']
                w=out/'result'/tag/'adapter_model.safetensors'
                assert not w.exists()
                scp(host+':'+dst+'/result/'+tag+'/adapter_model.safetensors',str(w))
                assert sha(w)==read(out/'result'/(tag+'_receipt.json'))['sha']
        write(out/'returned.json',dict(sha=h,rc=(out/'exitcode').read_text().strip()))
    if op=='idle':
        cmd('hostname; date -Is; nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv; ps -u "$USER" -o pid,etime,args | grep -E "python.*(train|runner|capture|step|generate|evaluate)|bash .*run.sh" | grep -v grep || true')
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        with Path(sys.argv[2]+'.'+sys.argv[3]+'.worker.log').open('x',encoding='utf8') as f:
            sys.exit(sp.run([sys.executable,'-X','utf8','-u','-m',__spec__.name,*sys.argv[2:]],creationflags=sp.CREATE_NO_WINDOW,stdout=f,stderr=sp.STDOUT).returncode)
    run(Path(sys.argv[1]),sys.argv[2])
