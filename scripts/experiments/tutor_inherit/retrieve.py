"""Fetch only the saved adapter after verifying the archive."""
from pathlib import Path
import sys,ctypes,subprocess as sp,shutil
from ..skill_evolution.transfer import sha,scp,host
from ..tutor_repair.task import read,write
def run(out):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    r=out/'result'
    d=read(r/'update.json')
    assert d['actual_steps']==1 and d['snapshot_equal']
    assert sha(out/'return.tar')==read(out/'returned.json')['sha']
    dst=read(out/'launch.json')['dest']
    assert dst=='opsd-bupt/runs/'+out.parent.name+'/'+out.name
    assert shutil.disk_usage(out).free>85000000
    f=r/'updated/adapter_model.safetensors'
    assert not f.exists()
    scp(host+':'+dst+'/result/updated/'+f.name,str(f))
    assert sha(f)==d['sha']
    write(out/'weight.json',dict(sha=sha(f),size=f.stat().st_size))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='hidden':
        with Path(sys.argv[2]+'.retrieve.log').open('x',encoding='utf8') as f:
            sys.exit(sp.run([sys.executable,'-X','utf8','-u','-m',__spec__.name,sys.argv[2]],creationflags=sp.CREATE_NO_WINDOW,stdout=f,stderr=sp.STDOUT).returncode)
    run(Path(sys.argv[1]))
