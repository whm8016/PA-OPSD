"""Use the existing server-side wait_card queue. No polling race, no shutdown.

A waiting packet contains data for one verified stage only. Each successor
is prepared after its own short batch has been returned and verified. Do
not use the immediate-mode lock together with the two wait_card guards.
"""
import ctypes
import datetime
import inspect
import re
import sys
import subprocess
from pathlib import Path

from . import R, SRC, DEVICES, TEACHER, START, CFG, hidden, sha, read, dump, rows, fixture
from ..study_cards.math_teacher import ship
# Capture before connect assigns its separate immediate-mode guard.
from ..study_cards.math_teacher.ship import launch as queued
from ..skill_evolution import transfer
from ..dk_teacher128.remote import connect, parent
from ..opd_evolution_research.adaptive.bridge import Bridge

PORT=21592
UUID=DEVICES[PORT]
WHERE='opsd-bupt/runs/adaptive_'+R.name
STAGES=('probe','focus','math','state','evolve','process','trim','recall')


def now():
    return datetime.datetime.now().astimezone().isoformat()


def inspect_transport():
    assert Path(inspect.getsourcefile(queued)).resolve()==Path(ship.__file__).resolve()
    src=inspect.getsource(queued)
    assert all(k in src for k in ('wait_card','flock -w 14400 8','flock -w 120 7','flock -n 9',
                                  'query-compute-apps','memory.free','AUTO_POWEROFF=0'))
    assert 'CREATE_NO_WINDOW' in inspect.getsource(transfer.call)
    assert 'CREATE_NO_WINDOW' in (SRC/'start.py').read_text('utf8')
    return {str(f):sha(f) for f in [Path(__file__),SRC/'start.py',Path(ship.__file__),
        Path(transfer.__file__),Path(inspect.getsourcefile(Bridge)),Path(inspect.getsourcefile(connect)),
        SRC/'probe.py',SRC/'recall.py',SRC/'run.py',SRC/'verify.py',R/'plan.json',R/f'live01_{PORT}.json']}


def command(s,adapter,k):
    assert k in STAGES and s.WHERE==WHERE
    worker={'probe':'probe_gpu','focus':'probe_gpu','recall':'recall_gpu'}.get(k,'deterministic')
    assert re.fullmatch(r'GPU-[0-9a-f-]{36}',UUID)
    cmd=f'env OPSD_EXPECTED_CARD={UUID} {s.PY} -B -u {worker}.py {s.MODEL} {parent}'
    if k not in ('probe','focus'):
        cmd+=' '+adapter
    assert 'flock' not in cmd
    return cmd,5400 if k in ('probe','focus') else 7200


def guard(text,cmd):
    assert text.count('.math_teacher_1218_'+UUID+'.lock')==1 and text.count('experiment-'+UUID+'.lock')==1
    assert text.count('.math_teacher_1218.lock')==1 and text.count('flock ')==3
    assert 'AUTO_POWEROFF=0' in text and 'shutdown' not in text and text.count(cmd)==1
    seq=['flock -w 14400 8','flock -w 120 7','query-gpu=uuid','memory.free','flock -n 9',
         'query-compute-apps=pid','timeout -k 30s',cmd]
    assert [text.index(v) for v in seq]==sorted(text.index(v) for v in seq)


def preflight(tag,ctl):
    dest=R/tag
    dest.mkdir()
    s=ctl.ship
    assert s is ship and s.WHERE==WHERE and s.launch is not queued
    assert read(R/f'live01_{PORT}.json')['verified']
    res=s.ssh(s.identity()+'date -Is; nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader')
    assert UUID in res and not ctypes.windll.kernel32.GetConsoleWindow()
    e=dict(utc=now(),port=PORT,uuid=UUID,live=res,flags=subprocess.CREATE_NO_WINDOW,console=False)
    dump(dest/'sample.json',e)
    f=WHERE+'/'+tag+'.json'
    s.ssh(s.identity()+f'test ! -e {f}')
    s.scp(dest/'sample.json',s.host+':'+f)
    s.scp(s.host+':'+f,dest/'echo.json')
    assert sha(dest/'echo.json')==sha(dest/'sample.json')
    tasks=ctl.queue()
    dump(dest/'verified.json',dict(files=inspect_transport(),port=PORT,uuid=UUID,echo=sha(dest/'echo.json'),
           when=now(),queue=tasks,roundtrip=True,flags=e['flags'],console=False,gpu_steps=0,api=0))
    print('hidden preflight',PORT,'GPU',UUID,'roundtrip ok',flush=True)


def prepare(job,arms):
    from . import run,probe,recall,verify
    match=re.fullmatch(r'([a-z]+)_(smoke|fit)(\d{2})',job.name)
    assert match and job.parent==R
    k,kind,num=match.groups()
    assert k in STAGES and bool(arms)==(k=='recall')
    pilot=kind=='smoke'
    p=job/'payload'
    if not p.exists():
        assert not job.exists()
        if k in ('probe','focus'):probe.package(job,pilot)
        elif k=='recall':recall.package(job,pilot,arms)
        else:run.package(job,k,pilot,PORT)
    cfg=read(p/'bind.json')
    assert cfg['smoke']==pilot and cfg['uuid']==UUID
    assert all(sha(p/file)==h for file,h in cfg['sha'].items())
    assert all(f.name in {*cfg['sha'],'bind.json','launch.sh'} and f.is_file() for f in p.iterdir())
    if k in ('probe','focus'):
        case,conditions=probe.selection(job)
        assert cfg['lock']==sha(case/'locked.json') and cfg['parent']==TEACHER
        assert cfg['conditions']==list(conditions) and cfg['sha']['probe_gpu.py']==sha(SRC/'probe_gpu.py')==read(case/'locked.json')['trainer']
        assert sha(case/'probe.jsonl')==read(case/'locked.json')['probe']
        assert rows(p/'probe.jsonl')==rows(case/'probe.jsonl')[:4 if pilot else 128]
        validate=probe.verify
    elif k=='recall':
        assert cfg['versions']==recall.checkpoints(arms) and cfg['lock']==sha(recall.S/'plan.json')
        assert cfg['sha']['recall_gpu.py']==sha(SRC/'recall_gpu.py')==read(recall.S/'plan.json')['gpu']
        assert rows(p/'public.jsonl')==recall.prepare()[:4 if pilot else 140]
        validate=recall.verify
    else:
        run.plan()
        assert cfg['key']==k and cfg['plan']==sha(R/'plan.json') and cfg['port']==PORT
        assert cfg['start']==START and cfg['teacher']==TEACHER and cfg['config']==CFG and cfg['deterministic']
        assert not cfg['ce_only'] and rows(p/'fit.jsonl')==fixture(k)
        assert cfg['sha']['dev.jsonl']==sha(run.J/'dev.jsonl')
        assert all(cfg['sha'][n]==read(R/'plan.json')['components'][n] for n in ('gpu.py','learn.py','code.zip','deterministic.py'))
        if k=='trim':
            v=read(R/'targets/trim.json')
            assert v['protocol']==sha(R/'长度补充.md') and v['source']==sha(SRC/'trim.py')
        if k in ('process','evolve'):
            from .focus import allowed
            allowed(k)
        validate=verify.verify
    if not pilot:
        short=R/(k+'_smoke'+num)
        validate(short)
        info=read(short/'verified.json')
        assert info.get('forward',info.get('n'))==4
        original=read(short/'payload/bind.json')
        assert {n:v for n,v in original.items() if n not in ('sha','smoke')}=={n:v for n,v in cfg.items() if n not in ('sha','smoke')}
        assert original['smoke'] and set(original['sha'])==set(cfg['sha'])
        assert all(original['sha'][n]==v for n,v in cfg['sha'].items() if n not in ('public.jsonl','probe.jsonl'))
    return k,validate


def submit(ctl,tag,name,arms):
    s=ctl.ship
    assert s is ship and s.launch is not queued and s.WHERE==WHERE
    d=R/tag
    pre=read(d/'verified.json')
    assert pre['roundtrip'] and not pre['console'] and pre['port']==PORT and pre['uuid']==UUID
    assert pre['files']==inspect_transport() and pre['echo']==sha(d/'echo.json')==sha(d/'sample.json')
    job=R/name
    k,validate=prepare(job,arms)
    p=job/'payload'
    cmd,limit=command(s,ctl.adapter,k)
    dest=WHERE+'/'+name
    if not (job/'launched.json').exists():
        assert not (job/'send.tgz').exists() and not (p/'launch.sh').exists()
        assert not any(not (v.parent/'returned.json').exists() for v in R.glob('*/launched.json'))
        alive=s.ssh(s.identity()+f'test ! -e {dest}; date -Is; nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader')
        assert UUID in alive
        waiting=ctl.queue()
        dump(job/'device.json',dict(time=now(),uuid=UUID,port=PORT,preflight=sha(d/'verified.json'),
             files=inspect_transport(),bind=sha(p/'bind.json'),queue=waiting,wait_card=True,checked=alive))
        assert queued(job,p,cmd,limit,wait_card=UUID)==dest
    rec=read(job/'launched.json')
    assert rec['remote']==dest and rec['command']==cmd and rec['sha']==sha(job/'send.tgz')
    assert rec['timeout']==limit and read(job/'device.json')['bind']==sha(p/'bind.json')
    guard((p/'launch.sh').read_text('utf8'),cmd)
    print('UUID queue',name,now(),flush=True)
    if not (job/'returned.json').exists():s.collect(job,dest,limit+14600)
    validate(job)
    print('verified',name,now(),flush=True)


def main(action,tag,*args):
    hidden()
    assert re.fullmatch(r'line\d\d',tag)
    assert action in ('check','runs','read')
    ctl=connect(R,PORT,UUID)
    if action=='check':
        assert not args
        return preflight(tag,ctl)
    if action=='read':
        a,b,*arms=args
        assert re.fullmatch(r'recall_smoke\d\d',a) and b==a.replace('_smoke','_fit')
        for n in (a,b):submit(ctl,tag,n,arms)
    else:
        assert args and len(set(args))==len(args)
        for n in args:submit(ctl,tag,n,[])


if __name__=='__main__':main(*sys.argv[1:])
