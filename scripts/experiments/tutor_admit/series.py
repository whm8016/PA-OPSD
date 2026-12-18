"""Hidden Windows client for the three audited rounds. Each next panel is built only from a verified archive."""
from . import ship,prepare,verify,assess
from .dk import main,now
from .plan import *
import contextlib,traceback,ctypes
def run(o,begin='1'):
    b=o.parent;o.mkdir();begin=int(begin)
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    assert read(b/'recheck_short02/ok.json')['receipts']['live']['empty']==0
    assert read(b/'pullshort02/done.json')['passed']
    assert digest(HERE/'cycle.py')==digest(b/'short02/worker.py')
    assert digest(HERE/'cycle.py')==read(b/'cycle01_in/manifest.json')['code']['worker.py']
    def invoke(key,fn,*args):
        print(now(),key,flush=True)
        add(o/'events.jsonl',dict(key=key,at=now(),state='start'))
        with (o/(key+'.log')).open('x',encoding='utf8') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
            try:fn(*args)
            except Exception:
                traceback.print_exc()
                raise
            finally:f.flush()
        add(o/'events.jsonl',dict(key=key,at=now(),state='done'))
    for r in range(begin,4):
        stage='cycle%02d'%r
        audit='audit_'+stage
        invoke(stage,ship.run,b/stage,'series' if r==1 else 'advance')
        invoke(audit,verify.verify,b/audit,stage)
        assert read(b/audit/'ok.json')['passed']
        if r==3:break
        k='%02d'%(r+1)
        dk='dkread'+k;report='feedback'+k;decision='route'+k
        invoke(dk,assess.judge,b/dk,audit)
        invoke(report,verify.feedback,b/report,audit,dk)
        invoke(decision,prepare.decisions,b/decision,report,'live')
        next_stage='cycle'+k+'_in'
        invoke(next_stage,prepare.build,b/next_stage,'train',k,stage,decision,'route01','short02')
    write(o/'done.json',dict(passed=True,at=now(),events=digest(o/'events.jsonl')))
if __name__=='__main__':main(run)
