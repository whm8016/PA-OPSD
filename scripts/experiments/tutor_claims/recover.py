"""Return immutable interrupted fit01 via registered shared storage, without using CUDA."""
import ctypes,tarfile,sys,subprocess as sp,os
from pathlib import Path
from ..skill_evolution.transfer import call,host,opts
from ..tutor_repair.task import digest,read,write

def collect(o,tag):
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    assert o.name=='tutor_claims_20261216_r1' and tag.isalnum()
    strict=opts+["-o","HostKeyAlias=[10.160.17.102]:21592"]
    assert all(sp.CREATE_NO_WINDOW and s for s in strict)
    remote='opsd-bupt/runs/'+o.name
    def ssh(cmd):return call('ssh',*strict,'-p','21647',host,'set -e;cd '+remote+';'+cmd)
    assert ssh("cd fit01; test ! -f exitcode; grep -q 'Terminated' run.log; sha256sum packet.tgz").split()[0]==read(o/'fit01.launch.json')['packet']
    arc=Path(os.environ['LOCALAPPDATA'])/'OPSD'/'archives'/o.name/tag
    arc.mkdir(parents=True)
    dest=arc/'fit01.tar'
    start=ssh('mkdir '+tag+';tar cf '+tag+'/fit01.tar -C fit01 result run.log; sha256sum '+tag+'/fit01.tar')
    print(start,flush=True)
    call('scp',*strict,'-q','-P','21647',host+':'+remote+'/'+tag+'/fit01.tar',str(dest))
    assert digest(dest)==start.split()[0]
    p=o/'fit01'
    p.mkdir()
    with tarfile.open(dest) as tar:
        for f in tar:
            if f.name.endswith('.safetensors'):
                tar.extract(f,arc,filter='data')
            else:tar.extract(f,p,filter='data')
    write(p/'interrupted.json',dict(original='21592',via='21647',exitcode=None,archive=str(dest),sha=digest(dest),weights=str(arc/'result'),log=digest(p/'run.log')))
    print('verified',dest,digest(dest))
if __name__=='__main__':
    if sys.argv[1]=='hidden':
        p=sp.run([sys.executable,'-u','-X','utf8','-m','scripts.experiments.tutor_claims.recover',*sys.argv[2:]],creationflags=sp.CREATE_NO_WINDOW,capture_output=True)
        print((p.stdout+p.stderr).decode('utf8','replace')[-1000:])
        sys.exit(p.returncode)
    collect(Path(sys.argv[1]),sys.argv[2])
