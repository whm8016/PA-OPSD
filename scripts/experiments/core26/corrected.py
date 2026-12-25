"""Isolate revised materials and all new outputs. Windows jobs launch hidden."""
import os,sys,subprocess,re,runpy
from datetime import datetime
from pathlib import Path
from . import dump,R as FIRST,hidden

HERE=FIRST.with_name('core26_20261221_r2')
MODULES={'repair','remote','review','probe','span','eval','readout','links','weights','receipt','numbers',
         'trajectory','figures','consistency','rating','tables','changes','supplement','viewer','account',
         'idle','inventory','notes','boundary','patch_check','study','labels','crosscheck','budget','settle','reference','branches','prep','recap','example72','spot','quality','sensitivity','patterns','sequence','accord','parent','neighbors','outcome','inspection','added_teacher','summary','closeout'}
def enter():
    # Only the named child process uses this root. No global environment or disk setting.
    package=sys.modules[__package__]
    assert package.R==FIRST and not any(k.startswith(package.__name__+'.') and k!=__name__ for k in sys.modules)
    package.R=HERE

def start(args):
    assert args and args[0] in MODULES and all(re.fullmatch('[a-z0-9_]+',a) for a in args)
    assert HERE.is_dir() and FIRST.name=='core26_20261221_r1'
    if args[0]=='eval' and args[1]=='online':
        raise ValueError('Revision grading requires cumulative project ledger')
    name=datetime.now().strftime('%H%M%S_%f')+'_'+'_'.join(args[:3])
    if args[0]=='remote' and args[1]=='run':
        assert all(re.fullmatch('(b[1-6]|p0)_(short|full)[0-9]{2}',n) for n in args[2:])
    fn=HERE/(name+'.log')
    with fn.open('xb') as f:
        p=subprocess.Popen([sys.executable,'-u','-B','-X','utf8','-m',__package__+'.corrected','child',*args],
           creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
           env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'})
    dump(fn.with_suffix('.start.json'),dict(pid=p.pid,mod=args[0],args=args[1:],scope=HERE.name))
    print(p.pid,fn)
if __name__=='__main__':
    if sys.argv[1]!='child':start(sys.argv[1:])
    else:
        hidden()
        assert sys.argv[2] in MODULES
        cmd=sys.argv[2];sys.argv=sys.argv[2:]
        enter()
        runpy.run_module(__package__+'.'+cmd,run_name='__main__',alter_sys=True)
