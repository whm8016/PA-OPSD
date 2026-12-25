"""Rebind the previously registered BUPT port to its observed replacement in this process only."""
import datetime
import os
import re
import subprocess
import sys
from pathlib import Path
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
from . import R,SRC,DEVICES,read,sha,dump,hidden
from . import line,probe,run,verify,recall,focus,two_batch,attest,idle

PORT=21592
OLD=DEVICES[PORT]
GPU='GPU-79418353-64b7-50fa-90c9-0d36c9aafdda'
RETIRED=R/'offline01/unreturned.json'
CURRENT=R/'identity06_21592.json'
PRIOR={'probe_smoke01','probe_fit01','clean_smoke01','clean_fit01','cleance_smoke01',
       'cleance_fit01','rawce_smoke01','rawce_fit01'}


def evidence():
    assert sha(RETIRED)=='45f40309bca0702be4c28fbb3f230d8002a1de0f8901948ab65890515c2e02d2'
    v=read(RETIRED)
    assert OLD==v['old_uuid']!=v['new_uuid']==GPU and v['port']==PORT
    assert all(sha(R/key)==s for key,s in v['witnesses'].items())
    assert read(CURRENT)['uuid']==GPU and read(CURRENT)['port']==PORT
    assert 'no result or live PID' in read(CURRENT)['reply']
    orphan=R/v['archive']
    assert orphan==RETIRED.parent/'focus_smoke01' and not (R/'focus_smoke01').exists()
    assert not any((orphan/p).exists() for p in ('returned.json','verified.json','return.tar'))
    assert not v['claimed_done'] and not v['results'] and 'interrupted_before_acquire'==v['status']
    assert all(sha(orphan/p)==s for p,s in v['files'].items())
    assert all(sha(RETIRED.parent/('remote.'+p))==v['remote'][p] for p in ['run.log','pid'])
    assert read(orphan/'launched.json')['sha']==sha(orphan/'send.tgz')==v['remote']['send.tgz']
    assert 'acquired' not in (RETIRED.parent/'remote.run.log').read_text('utf8')
    assert all(read(R/job/'payload/bind.json')['uuid']==OLD for job in PRIOR)
    return v


def validate_lineage(job):
    assert job.parent==R
    name=job.name
    if name in PRIOR:
        device=OLD
    else:
        assert re.fullmatch('(focus|probe|math|state|process|evolve|trim|relation|depth|recall)_(smoke|fit)[0-9]{2}',name)
        assert int(name[-2:])>=2
        device=GPU
    assert read(job/'payload/bind.json')['uuid']==device
    rec=read(job/'launched.json')
    assert device in rec['command'] and rec['remote']==line.WHERE+'/'+name
    assert rec['sha']==sha(job/'send.tgz')
    return device


@contextmanager
def rebound():
    evidence()
    originals={k:getattr(k,'verify') for k in (probe,verify)}
    inspect_base=line.inspect_transport
    def extra():
        pins=inspect_base()
        for p in (Path(__file__),CURRENT,RETIRED,SRC/'focus.py',SRC/'probe_gpu.py',SRC/'recall_gpu.py'):
            pins[str(p)]=sha(p)
        return pins
    def device_check(module):
        def call(job):
            gpu=validate_lineage(job)
            with patch.object(module,'DEVICES',{**DEVICES,PORT:gpu}):
                return originals[module](job)
        return call
    with ExitStack() as stack:
        for module in (line,probe,run,verify,recall,two_batch,idle):
            stack.enter_context(patch.object(module,'DEVICES',{**DEVICES,PORT:GPU}))
        stack.enter_context(patch.object(line,'UUID',GPU))
        stack.enter_context(patch.object(idle,'UUID',GPU))
        stack.enter_context(patch.object(line,'inspect_transport',extra))
        stack.enter_context(patch.object(focus,'verify',device_check(probe)))
        stack.enter_context(patch.object(attest,'verify',device_check(verify)))
        yield


def offline(*args):
    from . import transfer,recall_eval
    mode,*parts=args
    if mode=='check':
        with rebound():
            assert line.UUID==GPU and line.PORT==PORT and line.DEVICES[PORT]==GPU
            assert all(validate_lineage(R/v)==OLD for v in PRIOR)
            assert all(x['uuid']==GPU for x in [read(CURRENT)])
            old=read(R/'line01/verified.json')['files']
            current=line.inspect_transport()
            assert old.items()<=current.items()
        assert line.UUID==OLD and DEVICES[PORT]==OLD
        print('Prior return proofs and replacement identity validated')
        return
    with rebound():
        if mode=='focus':focus.score(*parts)
        elif mode=='attest':attest.main(*parts)
        elif mode=='transfer':transfer.main(*parts)
        elif mode=='recall':recall_eval.main(*parts)
        else:raise ValueError(mode)


def dispatch(action,tag,*names):
    hidden()
    assert re.fullmatch('line[0-9]{2}',tag) and int(tag[-2:])>1
    assert action in ('check','runs','read','two_check','two_runs')
    if action.endswith('check'):
        assert not names
    else:
        for name in (names[:2] if action=='read' else names):
            assert re.fullmatch('[a-z]+_(smoke|fit)[0-9]{2}',name)
            assert int(name[-2:])>=2
    with rebound():
        if action.startswith('two_'):
            two_batch.dispatch(action[4:],tag,*names)
        else:
            line.main(action,tag,*names)


def start(args):
    assert os.name=='nt' and args[0] in ('check','runs','read','two_check','two_runs')
    name=datetime.datetime.now().astimezone().strftime('%H%M%S_%f')+'_resume'
    logfile=R/(name+'.log')
    with logfile.open('xb') as log:
        p=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m',__package__+'.resume','dispatch',*args],
                  stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW,
                  env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'})
    dump(R/(name+'.start.json'),dict(module='resume',argv=args,pid=p.pid,log=str(logfile),expected=GPU))
    print(p.pid,logfile)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python assertions')
    operation,*args=sys.argv[1:]
    if operation=='start':start(args)
    elif operation=='dispatch':dispatch(*args)
    else:offline(operation,*args)
