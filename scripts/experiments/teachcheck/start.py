from . import R,dump
import sys,subprocess,os,re,datetime
mod,*args=sys.argv[1:]
assert all(re.fullmatch('[a-zA-Z0-9_]+',x) for x in [mod,*args])
log=R/(datetime.datetime.now().strftime('%H%M%S_%f')+'_'+mod+'_'+'_'.join(args[:2])+'.log')
with log.open('xb') as w:
 p=subprocess.Popen([sys.executable,'-u','-B','-X','utf8','-m',__package__+'.'+mod,*args],
 creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,stdout=w,stderr=subprocess.STDOUT,
 env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'})
dump(log.with_suffix('.start.json'),dict(pid=p.pid,mod=mod,args=args))
print(p.pid,log)
