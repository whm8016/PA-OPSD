"""Bind the new controls to the original audited zero-update worker and queue."""
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
from unittest.mock import patch

from . import R,SRC,TEACHER,DEVICES,rows,read,dump,lines,sha,hidden
from . import line,probe,two_read
from .two_questions import ARMS

PAYLOAD=R/'probe_smoke01/payload'
ARTIFACTS={'boot.py':'9414236eef773e81033562040087e714b95a602c4b169c1685a0a0359af5e369',
           'code.zip':'96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e',
           'probe_gpu.py':'a86d2f26aee6d16ab3301d74d1027e0fe54d28e3eb7c25c7d56c5a46d952a1fd'}


def selected(job):
    match=re.fullmatch(r'(relation|depth)_(smoke|fit)([0-9]{2})',job.name)
    if not match:
        raise ValueError(job.name)
    kind=match[1]
    return two_read.INPUT/kind,ARMS[kind]


def locked(job):
    folder,order=selected(job)
    proof=read(folder/'locked.json')
    assert proof['n']==128 and proof['parent']==TEACHER
    assert proof['conditions']==list(order) and proof['probe']==sha(folder/'probe.jsonl')
    assert proof['trainer']==ARTIFACTS['probe_gpu.py']==sha(SRC/'probe_gpu.py')
    assert all(sha(PAYLOAD/file)==h for file,h in ARTIFACTS.items())
    assert read(R/'probe_smoke01/verified.json')['parent']==TEACHER
    short='_smoke' in job.name
    subjects=rows(folder/'probe.jsonl')[:4 if short else 128]
    return folder,subjects,order,short


def bind(job,uuid):
    assert re.fullmatch('GPU-[a-f0-9-]{36}',uuid)
    folder,subjects,order,short=locked(job)
    p=job/'payload'
    if not p.exists():
        assert not job.exists()
        p.mkdir(parents=True)
        for k in ARTIFACTS:
            shutil.copyfile(PAYLOAD/k,p/k)
        lines(p/'probe.jsonl',subjects)
        hashes={**ARTIFACTS,'probe.jsonl':sha(p/'probe.jsonl')}
        dump(p/'bind.json',dict(conditions=list(order),seed=42,parent=TEACHER,uuid=uuid,smoke=short,
                                lock=sha(folder/'locked.json'),sha=hashes))
    cfg=read(p/'bind.json')
    assert cfg['conditions']==list(order) and cfg['smoke']==short and cfg['seed']==42
    assert cfg['lock']==sha(folder/'locked.json') and cfg['parent']==TEACHER and cfg['uuid']==uuid
    assert cfg['sha']=={**ARTIFACTS,'probe.jsonl':sha(p/'probe.jsonl')}
    assert all(sha(p/k)==v for k,v in cfg['sha'].items()) and rows(p/'probe.jsonl')==subjects
    assert all(v.is_file() and v.name in {*cfg['sha'],'bind.json','launch.sh'} for v in p.iterdir())
    return cfg


def check(job):
    assert job.parent==R and (job/'returned.json').is_file()
    assert read(job/'returned.json')['source']==line.WHERE+'/'+job.name
    bind(job,line.UUID)
    assert DEVICES[line.PORT]==line.UUID
    # Scope the legacy routing hooks to these two new named input folders for this call only.
    # probe.verify still checks the full archive, teacher, token boundaries, gradients and pilot.
    with patch.object(probe,'selection',selected):
        probe.verify(job)


def prepare(job,arms):
    assert job.parent==R and not arms
    _,samples,_,short=locked(job)
    if not short:
        pilot=job.with_name(job.name.replace('_fit','_smoke'))
        check(pilot)
        assert read(pilot/'verified.json')['forward']==4
        assert rows(pilot/'payload/probe.jsonl')==samples[:4]
    cfg=bind(job,line.UUID)
    if not short:
        saved=read(pilot/'payload/bind.json')
        assert saved['smoke'] and not cfg['smoke'] and saved['uuid']==cfg['uuid']
        assert saved['lock']==cfg['lock'] and saved['parent']==cfg['parent']
    return 'probe',check


def stage(tag):
    assert re.fullmatch(r'strictpack[0-9]{2}',tag)
    root=R/tag
    root.mkdir()
    audit=two_read.agreement()
    items={}
    for kind in ARMS:
        a,b=[root/f'{kind}_{suffix}00' for suffix in ('smoke','fit')]
        for job in (a,b):
            info=bind(job,line.UUID)
            prompts=rows(job/'payload/probe.jsonl')
            assert len(prompts)==(4 if info['smoke'] else 128)
            assert all(tuple(x['prompts'])==ARMS[kind] for x in prompts)
            assert not (job/'launched.json').exists() and not (job/'verified.json').exists()
            items[job.name]=dict(n=len(prompts),bind=sha(job/'payload/bind.json'),
                    token_positions=sum(len(x['sample'])+len(x['target']) for x in prompts)*len(ARMS[kind]))
        assert rows(a/'payload/probe.jsonl')==rows(b/'payload/probe.jsonl')[:4]
    dump(root/'verified.json',dict(dry=True,audit=audit,items=items,program=sha(Path(__file__)),
         worker=ARTIFACTS,api=0,gpu=0,updates=0,dev=0,launched=False))
    print(items)


@contextmanager
def guard_controls():
    base=line.inspect_transport
    def include_new_sources():
        sources=base()
        for f in [Path(__file__),SRC/'two_questions.py',SRC/'two_read.py',two_read.INPUT/'verified.json',
                  *(two_read.INPUT/k/'locked.json' for k in ARMS)]:
            sources[str(f)]=sha(f)
        return sources
    with patch.object(line,'inspect_transport',include_new_sources),patch.object(line,'prepare',prepare):
        yield


def dispatch(action,tag,*jobs):
    hidden()
    assert action in ('check','runs') and re.fullmatch(r'line[0-9]{2}',tag)
    if action=='check':
        assert not jobs
    else:
        assert len(jobs)==len(set(jobs)) and jobs
        for name in jobs:
            assert (R/name).parent==R
            selected(R/name)
    two_read.agreement()
    assert DEVICES[line.PORT]==line.UUID
    with guard_controls():
        line.main(action,tag,*jobs)


def start(args):
    """Manual Windows launcher, never called by offline tests or stage."""
    assert os.name=='nt' and args[0] in ('check','runs')
    module=__package__+'.two_batch'
    name=datetime.now().astimezone().strftime('%H%M%S_%f')+'_two_batch'
    path=R/(name+'.log')
    with path.open('xb') as f:
        p=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m',module,'dispatch',*args],
                stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW,
                env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'})
    dump(R/(name+'.start.json'),dict(module=module,argv=args,pid=p.pid,log=str(path)))
    print(p.pid,path)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('All assertions are required')
    op,*args=sys.argv[1:]
    if op=='stage':
        stage(*args)
    elif op=='start':
        start(args)
    elif op=='dispatch':
        dispatch(*args)
    else:
        raise ValueError(op)
