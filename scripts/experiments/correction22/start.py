"""No-window entry. Each log and PID is exclusive to its invocation."""
import sys, os, subprocess, datetime
from . import PORT,R,dump

def start(name,*args):
    assert name.isidentifier()
    stamp = datetime.datetime.now().strftime("%H%M%S_%f")+f"_{PORT}_{name}"
    log = R / (stamp+".log")
    with log.open("xb") as f:
        p = subprocess.Popen([sys.executable,"-u","-B","-X","utf8","-m",__package__+"."+name,*args],
            stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW,
            env={**os.environ,"PYTHONHASHSEED":"0","PYTHONUTF8":"1"})
    dump(log.with_suffix(".json"),dict(pid=p.pid,port=PORT,module=name,args=args,log=str(log)))
    print(p.pid,log)

if __name__=="__main__":
    start(*sys.argv[1:])
