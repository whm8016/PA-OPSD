"""One hidden, serial dispatcher per card. Existing outputs are read only."""
import sys,subprocess,time,ctypes,os
from ..v4_opsd128.dispatch import Path,dump,read,sha,HERE
def main(out,wait,port,*jobs):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    root=out.parent
    launcher=HERE.parent/'harness_forward140/silent.py'
    assert Path(sys.executable).name.lower()=='pythonw.exe'
    cfg=dict(wait=wait,port=port,jobs=jobs,console=False,entry=sha(Path(__file__)),launcher=sha(launcher),flags=subprocess.CREATE_NO_WINDOW)
    dump(out/'plan.json',cfg)
    if wait!='-':
        prev=root/wait
        while not (prev/'exit.txt').exists():time.sleep(2)
        assert (prev/'exit.txt').read_text().strip()=='0'
    for task in jobs:
        name,mode,arm,material,*extra=task.split(',')
        assert mode in ('short','full') and arm in set('ABERH')
        if (root/"stop").exists(): raise InterruptedError("stop requested before stage")
        script="lane"
        args=[port,arm,material,mode,*extra]
        job=root/name
        job.mkdir()
        cmd=[sys.executable,'-B','-X','utf8',str(launcher),str(job),'scripts.experiments.raw_opd128.'+script,*args]
        dump(out/(name+'.json'),dict(cmd=cmd,time=time.time()))
        print(time.time(),name,'start',flush=True)
        with (out/(name+'.log')).open('xb') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,check=True)
        assert read(job/'launch.json')['console'] is False and (job/'exit.txt').read_text().strip()=='0'
        rec=read(job/'verified.json')
        assert rec['arm']==arm and rec['steps']==(1 if mode=='short' else 32)
        print(time.time(),name,'verified',flush=True)
    dump(out/'verified.json',cfg)
if __name__=='__main__':main(Path(sys.argv[1]),*sys.argv[2:])
