"""Windows hidden launcher. All transport children also use CREATE_NO_WINDOW."""
import subprocess,sys,datetime,os,re
from . import R,dump
if __name__=='__main__':
    mod,*args=sys.argv[1:]
    assert mod in {'run','teach','judge','idle','probe','inspect_job','compare','transfer','recall','dispatch','line'}
    if mod in {'probe','recall'} and args[:1]==['run']:
        args=[mod,*args[1:]]
        mod='dispatch'
    name=datetime.datetime.now().astimezone().strftime('%H%M%S_%f')+'_'+mod
    log=R/(name+'.log')
    with log.open('xb') as f:
        p=subprocess.Popen([sys.executable,'-B','-u','-X','utf8','-m',__package__+'.'+mod,*args],
            stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'})
    dump(R/(name+'.start.json'),dict(module=mod,argv=args,pid=p.pid,log=str(log)))
    print(p.pid,log)
