"""No visible Windows consoles. One receipt per process."""
from . import R, PORT, dump
from datetime import datetime
import subprocess,sys,os
def start(module,args):
    stamp=datetime.now().strftime('%H%M%S_%f')+'_'+str(PORT)+'_'+module.rsplit('.',1)[-1]
    log=R/(stamp+'.log')
    with log.open("xb") as f:
        p=subprocess.Popen([sys.executable,'-B','-u','-X','utf8','-m',module,*args],
          env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'},
          stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
    dump(log.with_suffix('.json'),dict(port=PORT,pid=p.pid,module=module,args=args,log=str(log)))
    print(p.pid, log)
if __name__=='__main__':
    start('scripts.experiments.paper21.'+sys.argv[1],sys.argv[2:])
