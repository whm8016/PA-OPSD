import sys,os,subprocess,datetime
from . import R,dump
stem=datetime.datetime.now().strftime('%H%M%S_%f')+'_'+sys.argv[1]
log=R/(stem+'.log')
with log.open('xb') as f:
    p=subprocess.Popen([sys.executable,'-B','-u','-X','utf8','-m','scripts.experiments.five23.run',*sys.argv[1:]],env={**os.environ,'PYTHONHASHSEED':'0'},stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
dump(log.with_suffix('.json'),dict(pid=p.pid,args=sys.argv[1:],log=str(log)))
print(p.pid,log)
