"""Start an authorized scoring invocation silently and preserve separate logs."""
from pathlib import Path
import subprocess,sys,os,re

if __name__=='__main__':
    folder,mode,tag,count=sys.argv[1:]
    assert __debug__ and mode in ['judge','content'] and 0<int(count)<=1000
    assert re.fullmatch('ic[0-9]+' if mode=='judge' else 'official[0-9]+',tag)
    if mode=='content':assert int(count)==148
    path=Path(folder)
    assert (path/'config.json').exists() and os.name=='nt'
    with (path/(tag+'.log')).open('xb') as o,(path/(tag+'.err')).open('xb') as e:
        proc=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m',__package__+'.'+mode,folder,tag,count],
            creationflags=subprocess.CREATE_NO_WINDOW,env=dict(os.environ,PYTHONHASHSEED='0'),
            stdin=subprocess.DEVNULL,stdout=o,stderr=e)
        print(proc.pid)
