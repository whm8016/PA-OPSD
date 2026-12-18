"""Single-stage BUPT transfer. Waiting never starts a second job while a queue is live."""
import sys,time,tarfile,ctypes,re,subprocess as sp,datetime,os
from pathlib import Path
from ..tutor_repair.task import digest,read,write,rows
from ..skill_evolution.transfer import ssh,scp,host,call,opts
PORT=os.environ.get("TUTOR_CLAIMS_PORT","21592")
assert PORT in ('21592','21647')
if PORT=='21647':
    strict=opts+['-o','HostKeyAlias=[10.160.17.102]:21592']
    def ssh(cmd):return call("ssh",*strict,"-p",PORT,host,cmd)
    def scp(a,b):return call("scp",*strict,"-q","-P",PORT,str(a),str(b))
CODE=Path(__file__).parent
OLD=CODE.parent/'tutor_repair'
PINS=['d4f67bea812639d318983c3a2c6b3e253f46e8e1d37e8f8a10784cc9c1694634','e7f458e35c312120ac0dfe5d4f565e931defabbba748aafc734f8a61e3d92c33']
ALIGNED=('confirm02','gate01','dev01','original01')
def package(o,tag):
    panel=o/'cross01'
    assert read(o/'token01/ok.json')['original_ids_checked']==140
    assert [digest(OLD/f) for f in ['runner.py','task.py']]==PINS
    target=o/(tag+'.tgz')
    with tarfile.open(target,'x:gz') as t:
        t.add(OLD/'runner.py',arcname='engine.py')
        t.add(OLD/'task.py',arcname='task.py')
        for f in ['blocks.py','train.py','objective.py','run.sh']:
            t.add(CODE/f,arcname=f)
        if tag in ALIGNED:
            for f in ['aligned.py','run_aligned.sh']:t.add(CODE/f,arcname=f)
            expected=dict(start=read(o/'fit01/result/config.json')['parent'],**read(o/'fit01/verified.json')['models'])
            pin=o/'adapter_hashes.json'
            if not pin.exists():write(pin,expected)
            assert read(pin)==expected
            t.add(pin,arcname='adapter_hashes.json')
        t.add(o/'训练预注册.md',arcname='plan.md')
        # The registered previous experiment uses a manifest for all stages.
        for f,h in read(panel/'manifest.json')['files'].items():
            assert digest(panel/f)==h
            t.add(panel/f,arcname='panel/'+f)
        t.add(panel/'manifest.json',arcname='panel/manifest.json')
    return target

def invoke(o,stage,op):
    assert __debug__ and re.fullmatch('tutor_claims_[0-9]+_r[0-9]+',o.name)
    assert re.fullmatch('(smoke|confirm|fit|gate|dev|original)[0-9][0-9]',stage)
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    dest='opsd-bupt/runs/'+o.name+'/'+stage
    prefix='set -e; cd '+dest+'; '
    def log(*text):
        with (o/'access.log').open('a',encoding='utf8') as f:
            print(datetime.datetime.now().astimezone().isoformat(),stage,op,*text,file=f)
        print(*text,flush=True)
    def stat(cmd):
        for j in range(5):
            try:return ssh(cmd).strip()
            except RuntimeError:
                if j==4:raise
                time.sleep(15)
    def free():
        return stat("test $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -gt 23000 && test -z \"$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)\" && echo YES || echo NO")=='YES'
    if op=='check':
        info=stat('cd ~/opsd-bupt && hostname && date -Is && nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv')
        log(info)
        tmp=o/(stage+'.transport.sha')
        assert not tmp.exists()
        scp(host+':opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform/adapter/adapter_config.json',str(tmp))
        assert digest(tmp)=='16bbc533a256daa7ad47adf1afbb47a448d98f6ad16521edfb9a9a546d1fdb28'
        if PORT=='21647':
            assert 'GPU-0f893fab-7c2d-d967-f04e-26337226f447' in stat('nvidia-smi --query-gpu=uuid --format=csv,noheader')
        log('SSH SCP hidden OK',host,PORT)
        return
    if op=='queued':
        assert stage.startswith('confirm')
        old=o.parent/'order_consistency_20261216_r1'
        names=read(old/'queue21592.json')
        assert names[-1]=='joint314'
        for i in range(360):
            complete=all((old/n/'audit.json').exists() for n in names)
            done=any('returned all' in t for t in (old/'watch21592.log').read_text('utf8').splitlines()[-3:])
            latest=next(n for n in reversed(names) if (old/(n+'.launch.json')).exists())
            launch=read(old/(latest+'.launch.json'))
            assert launch['port']=='21592' and str(launch['pid']).isdigit()
            snap=stat("cd opsd-bupt/runs/order_consistency_20261216_r1 && date -Is; ps -p "+str(launch['pid'])+" -o pid,etime,comm || true; tail -c 98 "+latest+".log; echo; nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv")
            log(latest,snap)
            if complete and done and free():return invoke(o,stage,'launch')
            time.sleep(90)
        raise TimeoutError('No launch. Recheck existing queue.')
    if op=='idle':
        assert not (o/(stage+'.launch.json')).exists() and not (o/stage).exists()
        for i in range(360):
            if stage=='confirm02' and PORT=='21647':
                prior=stat('cd opsd-bupt/runs/next_step_20261216_r1; date -Is; tail -c 90 math.log; echo; if test -s direction_full.exit;then echo FINAL $(cat direction_full.exit);else echo WAIT;fi')
                log(prior)
                if not prior.endswith('FINAL 0'):
                    if 'FINAL ' in prior:raise RuntimeError('Check previous queue')
                    time.sleep(35)
                    continue
            if free():
                time.sleep(2)
                if free():return invoke(o,stage,'launch')
            log('waiting',stat('date -Is; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv'))
            time.sleep(20)
        raise TimeoutError('Not launched')
    if op=='launch':
        assert not (o/stage).exists() and not (o/(stage+'.launch.json')).exists()
        assert ('SSH SCP hidden OK '+host+' '+PORT) in (o/'access.log').read_text('utf8')
        if PORT=='21647':
            assert 'GPU-0f893fab-7c2d-d967-f04e-26337226f447' in stat('nvidia-smi --query-gpu=uuid --format=csv,noheader')
            assert stage in (*ALIGNED,'original01')
            assert read(o/'cpu_probe03/verified.json')['ok']
        mode=re.sub('[0-9]+','',stage)
        if stage in ('gate01','dev01','original01'):
            receipt=read(o/'confirm02/verified.json')
            assert receipt['ok'] and receipt['eligible_to_continue']
            for f in ['aligned.py','run_aligned.sh']:assert digest(CODE/f)==receipt['code'][f]
        prev={'smoke':'confirm01','fit':'smoke01','gate':'fit01','dev':'gate01','original':'dev01'}.get(mode)
        if prev:
            approval=read(o/prev/'verified.json')
            assert approval['ok'] and approval['eligible_to_continue']
            assert approval['plan']==digest(o/'训练预注册.md')
            for f in ['blocks.py','objective.py','train.py','run.sh']:assert digest(CODE/f)==approval['code'][f]
        assert free()
        pkt=package(o,stage)
        ssh('set -e; mkdir -p opsd-bupt/runs/'+o.name+'; mkdir '+dest)
        scp(str(pkt),host+':'+dest+'/packet.tgz')
        entry='run_aligned.sh' if stage in ALIGNED else 'run.sh'
        log(ssh(prefix+'echo "'+digest(pkt)+'  packet.tgz"|sha256sum -c -; tar xzf packet.tgz; bash -n '+entry))
        assert free()
        pid=ssh(prefix+'test ! -e run.log; nohup bash '+entry+' '+stage+' >run.log 2>&1 </dev/null & echo $!').strip()
        assert pid.isdigit()
        write(o/(stage+'.launch.json'),dict(pid=pid,remote=dest,port=int(PORT),packet=digest(pkt),date=datetime.datetime.now().astimezone().isoformat()))
        log('launched',pid)
        return
    if op in ['status','watch']:
        while True:
            v=stat(prefix+'date -Is; tail -c 340 run.log; echo; nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv; if test -f exitcode; then echo END $(cat exitcode); fi')
            log(v)
            if 'END ' in v or op=='status':return
            time.sleep(30)
    if op=='get':
        target=o/(stage+'.tar')
        assert not target.exists() and not (o/stage).exists()
        h=stat(prefix+'test -f exitcode; test -f return.tar || tar cf return.tar exitcode run.log $(if test -d result; then echo result; fi); sha256sum return.tar').split()[0]
        scp(host+':'+dest+'/return.tar',str(target))
        assert h==digest(target)
        (o/stage).mkdir()
        with tarfile.open(target) as t:t.extractall(o/stage,filter='data')
        log('downloaded',h,(o/stage/'exitcode').read_text().strip())
        return
    raise ValueError(op)
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        proc=sp.run([sys.executable,'-u','-X','utf8','-m','scripts.experiments.tutor_claims.transport',*sys.argv[2:]],
            creationflags=sp.CREATE_NO_WINDOW,capture_output=True)
        print((proc.stdout+proc.stderr).decode('utf8','replace')[-800:])
        sys.exit(proc.returncode)
    invoke(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
