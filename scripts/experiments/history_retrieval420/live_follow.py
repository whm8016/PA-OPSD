"""Local postprocessing. No remote controls and no API. No writes to the user's Word document."""
import sys,ctypes,time,datetime
from .live_gpu import ROOT,read,sha,dump
from .live_readout import audit
from .live_guard import run
from pathlib import Path
import os,psutil

def main(folder):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    jobs={'old':'train02_old','retain':'train02_retain','full':'train03_full'}
    watch={'full':'watch_train21592c','old':'watch_train21647b','retain':'watch_train21647b'}
    out=ROOT/folder
    out.mkdir()
    dump(out/'config.json',dict(jobs=jobs,watch=watch,api=0,code=sha(Path(__file__))))
    complete=set()
    failed=set()
    while True:
        state={}
        for arm,base in jobs.items():
            formal=ROOT/(base+'_formal')
            smoke=ROOT/(base+'_smoke')
            where=formal if formal.exists() else smoke
            pid=read(ROOT/watch[arm]/'launch.json')['pid']
            if (formal/'verified.json').exists():
                if arm not in complete:
                    loc=out/arm;loc.mkdir()
                    audit(loc,[arm])
                    guard=loc/'flags';guard.mkdir()
                    run(guard,str(loc.relative_to(ROOT)),[arm])
                    complete.add(arm)
                state[arm]=dict(verified=read(formal/'verified.json'),results=read(out/arm/'summary.json'))
            elif not psutil.pid_exists(pid):
                state[arm]=dict(failed=True,log=watch[arm])
                if arm not in failed:
                    failed.add(arm)
                    print(arm,'monitor stopped without verification',flush=True)
            elif (where/'progress.log').exists():
                msg=(where/'progress.log').read_text(encoding='utf8').strip().splitlines()
                state[arm]=dict(stage=where.name,last=msg[-4:])
            else:state[arm]=dict(stage='queued')
        stamp=datetime.datetime.now().astimezone().isoformat()
        dump(out/'status.tmp',dict(at=stamp,jobs=state))
        os.replace(out/'status.tmp',out/'status.json')
        if len(complete|failed)==3:break
        time.sleep(35)
    dump(out/'end.json',dict(verified=sorted(complete),failed=sorted(failed),at=stamp))
if __name__=='__main__':main(sys.argv[1])
