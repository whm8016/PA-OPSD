"""Restore the 21592 queue after a verified pre-acquisition interruption.

Runs are still launched and checked by the original line/resume entry points.
The only change is that we select the verified device for each launch epoch.
"""
import datetime, os, re, sys, subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch
from . import R,SRC,DEVICES,read,dump,sha,hidden
from . import resume,line,probe,verify,recall,run,two_batch,idle,modal,modal_batch
from . import returned_generations as returns,grade_return,modal_read

PORT=21592
PREVIOUS=resume.validate_lineage
BASE=resume.rebound
OLD2={'focus_smoke02','focus_fit02','math_smoke02','math_fit02'}
PROOF=R/'offline02/unreturned.json'
IDENTITY=R/'identity07_21592.json'
BOUND='d9b7051a398c3b78950dc10d0dcb26bc2a24c16df8cc4ca4cb0128bf6e10dc19'
GPU='GPU-760c40d5-8d01-5096-8dba-8e3e117f1550'


def evidence():
    previous=resume.evidence()
    assert PORT==resume.PORT and previous['new_uuid']==resume.GPU
    assert sha(PROOF)==BOUND
    p=read(PROOF)
    assert re.fullmatch('GPU-[0-9a-f-]{36}',GPU) and p['new_uuid']==GPU
    assert p['old_uuid']==resume.GPU and p['port']==PORT and p['queue_id']==47223
    assert p['status']=='interrupted_before_acquire'
    assert not p['claimed_done'] and not p['results'] and not p['exit_observed']
    assert p['prior']==line.WHERE+'/state_smoke02' and p['replacement']=='state_smoke03'
    assert p['remote_untouched'] and p['archive']=='offline02/state_smoke02'
    assert sha(IDENTITY)==p['witnesses'][IDENTITY.name]
    assert all(sha(R/f)==s for f,s in p['witnesses'].items())
    ident=read(IDENTITY)
    assert ident['uuid']==GPU and ident['port']==PORT and 'no result or live PID' in ident['reply']
    dead=R/p['archive']
    assert dead.parent==PROOF.parent and not (R/'state_smoke02').exists()
    assert not any((dead/x).exists() for x in ('return.tar','returned.json','verified.json','result','exitcode'))
    assert all(sha(dead/f)==h for f,h in p['files'].items())
    assert read(dead/'payload/bind.json')['uuid']==resume.GPU
    assert read(dead/'launched.json')['remote']==p['prior']
    assert p['remote']['send.tgz']==sha(dead/'send.tgz')==read(dead/'launched.json')['sha']
    assert all(p['remote'][k]==sha(dead/'payload'/k) for k in ('bind.json','launch.sh'))
    for k in ('run.log','pid'):
        assert sha(PROOF.parent/('remote.'+k))==p['remote'][k]
    assert int((PROOF.parent/'remote.pid').read_text('utf8').strip())==47223
    queue=(PROOF.parent/'remote.run.log').read_text('utf8').splitlines()
    assert len(queue)==2 and queue[0]=='queued'
    assert all(PREVIOUS(R/key)==resume.GPU for key in OLD2)
    assert all(PREVIOUS(R/key)==resume.OLD for key in resume.PRIOR)


def route(job):
    assert job.parent==R
    if job.name in OLD2 | resume.PRIOR:
        return PREVIOUS(job)
    assert re.fullmatch('(state|trim|relation|depth|recall|probe)_(smoke|fit)[0-9]{2}',job.name)
    assert int(job.name[-2:])>=3
    rec=read(job/'launched.json')
    assert rec['remote']==line.WHERE+'/'+job.name and rec['sha']==sha(job/'send.tgz')
    assert ('OPSD_EXPECTED_CARD='+GPU+' ') in rec['command'] and read(job/'payload/bind.json')['uuid']==GPU
    assert read(job/'device.json')['uuid']==GPU
    return GPU


@contextmanager
def bound():
    evidence()
    with BASE(), ExitStack() as stack:
        prev=line.inspect_transport
        def pins():
            registered=prev()
            for p in (Path(__file__),PROOF,IDENTITY):
                registered[str(p)]=sha(p)
            return registered
        for module in (line,probe,verify,run,recall,two_batch,idle):
            stack.enter_context(patch.object(module,'DEVICES',{**DEVICES,PORT:GPU}))
        for module in (line,idle):stack.enter_context(patch.object(module,'UUID',GPU))
        stack.enter_context(patch.object(line,'inspect_transport',pins))
        yield


@contextmanager
def patch_all():
    with patch.object(resume,'rebound',bound),patch.object(resume,'validate_lineage',route):
        yield


@contextmanager
def use():
    with patch_all(),bound():
        yield


def check():
    with use():
        assert line.UUID==GPU==idle.UUID==line.DEVICES[PORT]
        for name in sorted(OLD2 | resume.PRIOR):
            got=returns.one(R/name)
            assert got['uuid']==route(R/name)
        assert read(R/'line02/verified.json')['files'].items()<=line.inspect_transport().items()
    assert resume.rebound is BASE and resume.validate_lineage is PREVIOUS
    assert resume.GPU!=resume.OLD==line.UUID==DEVICES[PORT]
    print('Returned first and second device archives revalidated',GPU)


def can(mode,tag,*jobs):
    assert (mode=='check' and not jobs) or (mode=='runs' and jobs==modal.NAMES)
    assert re.fullmatch('line[0-9]{2}',tag) and int(tag[-2:])>=75
    modal.prepare(modal.HERE,False)
    with modal_batch.bindings():
        assert read(R/'canpack01/verified.json')['transport'].items()<=line.inspect_transport().items()
        if mode=='runs':
            for kind in ('depth','recall'):
                f=[j for j in R.glob(kind+'_fit[0-9][0-9]') if (j/'verified.json').exists()]
                assert len(f)==1 and returns.one(f[0])['exit']==0
                if kind=='depth':assert read(f[0]/'verified.json')['forward']==128
        line.main(mode,tag,*jobs)


def dispatch(action,*args):
    hidden()
    with patch_all():
        if action=='grade':grade_return.stage(*args)
        elif action=='idle':returns.main(*args)
        elif action in ('can_check','can_runs'):can(action[4:],*args)
        else:
            assert action in ('check','runs','read','two_check','two_runs')
            for name in (args[1:3] if action=='read' else args[1:]):
                assert re.fullmatch('(state|trim|recall|relation|depth)_(smoke|fit)[0-9]{2}',name)
                assert int(name[-2:])>=3
            resume.dispatch(action,*args)


def start(args):
    assert os.name=='nt' and args and args[0] in ('check','runs','read','two_check','two_runs','can_check','can_runs','idle','grade')
    name=datetime.datetime.now().astimezone().strftime('%H%M%S_%f')+'_recover'
    log=R/(name+'.log')
    with log.open('xb') as f:
        p=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m',__package__+'.recover','dispatch',*args],
             stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW,
             env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'})
    dump(R/(name+'.start.json'),dict(module='recover',argv=args,pid=p.pid,log=str(log),expected=GPU))
    print(p.pid,log)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    op,*args=sys.argv[1:]
    if op=='start':start(args)
    elif op=='dispatch':dispatch(*args)
    elif op=='local':check()
    elif op=='canread':
        with patch_all():modal_read.run(*args)
    else:
        assert op in ('recall','attest')
        with patch_all():resume.offline(op,*args)
