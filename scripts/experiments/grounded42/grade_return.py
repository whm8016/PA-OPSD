"""Verify completed readouts per device before invoking the existing official grading entry point."""
import os,re,sys,datetime,subprocess
from pathlib import Path
from unittest.mock import patch
from . import R,dump,read,sha,hidden
from . import judge,attest,resume,returned_generations as returns,readout


def audit(blind,arms):
    assert re.fullmatch('blind[0-9]{2}',blind)
    assert len(arms)==len(set(arms)) and arms
    home=R/blind
    assert (home/'result.json').is_file() and (home/'lock.json').is_file()
    readout.finish(home)
    sources=read(home/'binding.json')['files']
    assert set(arms)<=set(sources)
    proof=dict(blind=blind,marks=sha(home/'result.json'),files={},program=sha(Path(__file__)),judge=sha(Path(judge.__file__)))
    for arm in arms:
        j=judge.job(arm)
        assert sources[arm]==sha(j/'result/responses.jsonl')
        original=returns.one(j)
        assert original['exit']==0
        v=judge.verify(j)
        assert v['arm']==arm and v['n']==140 and v['steps']==32 and v['first_replayed']
        assert v['device']==original['uuid'] and sha(j/'verified.json')==original['verification']
        proof['files'][arm]=original
    return proof


def stage(mode,tag,blind,*args):
    hidden()
    assert re.fullmatch('(dry|score|localcheck)[0-9]{2}',tag) and tag.startswith(mode)
    assert mode in ('dry','score','localcheck')
    out=R/tag
    out.mkdir()
    with resume.rebound(),patch.object(judge,'verify',attest.verify):
        judge.config()
        before=judge.check_budget()
        arms=list(args)
        record=audit(blind,arms)
        record.update(before=list(before),arms=arms,mode=mode)
        dump(out/'device_receipt.json',record)
        if mode!='localcheck':
            if mode=='score':
                base={**record,'mode':'dry'}
                ok=[p for p in R.glob('dry[0-9][0-9]/device_receipt.json') if read(p)==base
                    and (p.parent/'verified.json').is_file()]
                assert len(ok)==1
                q=ok[0].parent
                r=read(q/'verified.json')
                setup=read(q/'schedule.json')
                assert not r['scoring'] and r['job_plan']==sha(q/'schedule.json') and setup['arms']==arms
                assert all(sha(judge.D/(k+'.jsonl'))==v for k,v in setup['inputs'].items())
                assert setup['left']+before[0]<=judge.CAP
            judge.stage(out,arms,mode=='score')
        if mode!='score':assert judge.check_budget()==before
        print('checked',mode,tag,arms,judge.check_budget(),flush=True)


def start(args):
    assert os.name=='nt' and args[0] in ('localcheck','dry','score')
    name=datetime.datetime.now().astimezone().strftime('%H%M%S_%f')+'_grade_return'
    log=R/(name+'.log')
    with log.open('xb') as f:
        p=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m',__package__+'.grade_return','stage',*args],
            stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW,
            env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'})
    dump(R/(name+'.start.json'),dict(module='grade_return',argv=args,pid=p.pid,log=str(log)))
    print(p.pid,log)


if __name__=='__main__':
    assert __debug__
    task,*args=sys.argv[1:]
    if task=='start':start(args)
    elif task=='stage':stage(*args)
    else:raise ValueError(task)
