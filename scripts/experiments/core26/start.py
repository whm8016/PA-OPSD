"""Windows only, hidden parent and hidden SSH/SCP. No recurring task."""
from . import R, dump
import sys,os,subprocess,re
from datetime import datetime

if __name__=='__main__':
    mod,*args=sys.argv[1:]
    assert mod in ['audit','build','remote','eval','review','readout','probe','notes'] and all(re.fullmatch('[a-z0-9_]+',x) for x in args)
    fn=R/(datetime.now().strftime('%H%M%S_%f')+'_'+mod+'_'+'_'.join(args[:2])+'.log')
    with fn.open('xb') as w:
        p=subprocess.Popen([sys.executable,'-u','-B','-X','utf8','-m',__package__+'.'+mod,*args],
           creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,stdout=w,stderr=subprocess.STDOUT,
           env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'})
    dump(fn.with_suffix('.start.json'),dict(pid=p.pid,mod=mod,args=args))
    print(p.pid,fn)
