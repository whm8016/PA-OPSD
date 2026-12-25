"""Run the foreground coordinator and all its transport children in hidden windows."""
import subprocess as sp
import datetime as dt
import os, sys
from . import R, dump

def main():
    mod,*args=sys.argv[1:]
    assert mod in ("remote","batch","grade","report","idle","history_review","placement","dashboard","reference",
                   "carry","cross_read","card_audit","recency","relevance","first_step","odds","excerpts","tables",
                   "replication","natural","stability","recall","receipts")
    R.mkdir(exist_ok=True,parents=True)
    tag=dt.datetime.now().strftime("%m%d_%H%M%S_%f")+"_"+mod
    f=R/(tag+".log")
    with f.open("xb") as log:
        proc=sp.Popen([sys.executable,"-B","-u","-X","utf8","-m",__package__+"."+mod,*args],
           stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW,
           env={**os.environ,"PYTHONHASHSEED":"0","PYTHONUTF8":"1"})
    dump(R/(tag+".start.json"),dict(pid=proc.pid,args=args,log=str(f),module=mod))
    print(proc.pid,f)
if __name__=="__main__":
    main()
