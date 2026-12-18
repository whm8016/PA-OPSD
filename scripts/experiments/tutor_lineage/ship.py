from pathlib import Path
import sys,time,datetime,ctypes,re,subprocess as sp,tarfile
from ..skill_evolution.transfer import host,ssh,scp,sha
from ..tutor_repair.task import read,write,add
HERE=Path(__file__).parent
def run(out,op):
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    root=out.parent;stage=out.name
    assert root.name=='tutor_lineage_20261216_r1' and re.fullmatch('(fork|capture|smoke|fit|order)[0-9]{2}',stage)
    assert read(root/'access01/checked.json')['port']==21592
    probe=stage.startswith('fork')
    prior=root.parent/'tutor_inherit_20261216_r1'
    dst='opsd-bupt/runs/'+(prior.name if probe else root.name)+'/'+stage
    def cmd(c):
        for attempt in range(5):
            try:
                v=ssh(c).strip()
                break
            except RuntimeError:
                if attempt==4 or 'tail -c' not in c:raise
                time.sleep(10)
        add(root/'access.jsonl',dict(at=datetime.datetime.now().astimezone().isoformat(),stage=stage,op=op,msg=v[-1400:]))
        return v
    prefix='set -e; cd '+dst+'; '
    if op=='start':
        out.mkdir()
        panel=prior/'update02' if probe else root/'panel01'
        pkg=out/'packet.tgz';old=HERE.parent/'tutor_repair'
        assert sha(old/'runner.py')=='d4f67bea812639d318983c3a2c6b3e253f46e8e1d37e8f8a10784cc9c1694634'
        assert sha(old/'task.py')=='e7f458e35c312120ac0dfe5d4f565e931defabbba748aafc734f8a61e3d92c33'
        text=(old/'runner.py').read_text('utf8').split('def prefix(')[0]
        text=text.replace('lr=2e-5,','lr=m.get("lr",0),').replace('batch=4,','generation_batch=4,').replace('views=2,','views=1,').replace('prefix=56,','prefix=0,')
        if stage.startswith(('smoke','fit')):
            text=text.replace('lr=m.get("lr",0),','lr=2e-5,').replace('generation_batch=4,','generation_batch=16,')
        if stage.startswith('order'):
            assert read(root/'fit01/returned.json')['rc']=='0'
            text=text.replace('generation_batch=4,','generation_batch=16,').replace('dev=192,','dev=48,')
        (out/'engine.py').write_text(text,'utf8',newline='\n')
        with tarfile.open(pkg,'x:gz') as tar:
            for f in [out/'engine.py',old/'task.py',HERE/'run.sh']+([HERE.parent/'tutor_inherit/fork_probe.py'] if probe else [HERE/'learn.py',HERE/'skill.py']):
                tar.add(f,arcname=f.name)
            tar.add(root/'计划.md',arcname='plan.md')
            if stage.startswith('order'):tar.add(HERE/'order.py',arcname='order.py')
            for f in panel.glob('*.json*'):tar.add(f,arcname='panel/'+f.name)
        if probe:assert sha(out/'engine.py')==sha(prior/'smoke01/engine.py')
        cmd('set -e; mkdir -p opsd-bupt/runs/'+root.name+'; mkdir '+dst)
        scp(str(pkg),host+':'+dst+'/packet.tgz')
        cmd(prefix+"echo '"+sha(pkg)+"  packet.tgz'|sha256sum -c -; tar xzf packet.tgz; bash -n run.sh")
        pid=cmd(prefix+'test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 23000; test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; test ! -e run.log; nohup bash run.sh '+stage+' >run.log 2>&1 </dev/null & echo $!')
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
        h=cmd(prefix+"tar --exclude='*.safetensors' -cf return.tar run.log exitcode $(test ! -d result || echo result); sha256sum return.tar").split()[0]
        scp(host+':'+dst+'/return.tar',str(arc))
        assert sha(arc)==h
        with tarfile.open(arc) as a:a.extractall(out,filter='data')
        write(out/'returned.json',dict(sha=h,rc=(out/'exitcode').read_text().strip()))
    if op=='idle':
        cmd('hostname; date -Is; nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv; ps -u "$USER" -o pid,etime,args | grep -E "python.*(train|runner|capture|step|generate|evaluate)|bash .*run.sh" | grep -v grep || true')
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        with Path(sys.argv[2]+'.'+sys.argv[3]+'.worker.log').open('x',encoding='utf8') as f:
            sys.exit(sp.run([sys.executable,'-X','utf8','-u','-m',__spec__.name,*sys.argv[2:]],creationflags=sp.CREATE_NO_WINDOW,stdout=f,stderr=sp.STDOUT).returncode)
    run(Path(sys.argv[1]),sys.argv[2])
