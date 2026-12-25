"""Enqueue only the two registered can-vs-did passes with the unchanged no-update worker."""
import os,sys,subprocess,datetime,re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from . import R,SRC,dump,read,rows,sha,hidden
from . import line,resume,two_batch,modal


def selected(job):
    assert job.name in modal.NAMES
    return modal.HERE,modal.GROUPS


def anchor(job):
    from safetensors import safe_open
    import torch
    tasks=rows(job/'payload/probe.jsonl')[:4]
    count=0
    with safe_open(job/'result/anchor.safetensors',framework='pt',device='cpu') as z:
        for t in tasks:
            assert t['focus']['target']==t['focus']['sample']
            for label in modal.GROUPS:
                base=f"{t['i']}_{label}_"
                a,b=[z.get_tensor(base+side) for side in ('sample','target')]
                assert len(a)==len(b)==152064 and torch.isfinite(a).all() and torch.equal(a,b)
                count+=1
    assert count==12
    p=job/'equal_prefix.json'
    d=dict(anchors=count,verified=sha(job/'verified.json'),file=sha(job/'result/anchor.safetensors'),
           program=sha(Path(__file__)),torch_equal=True)
    if not p.exists():dump(p,d)
    assert read(p)==d


@contextmanager
def bindings():
    with resume.rebound(),two_batch.guard_controls(),patch.object(two_batch,'selected',selected):
        orig=line.inspect_transport; verify=two_batch.check
        def files():
            pins=orig()
            for f in (Path(__file__),Path(modal.__file__),modal.PLAN,modal.SOURCE,modal.HERE/'locked.json',
                      SRC/'modal_read.py',modal.OLD/'verified.json'):
                pins[str(f)]=sha(f)
            return pins
        def check(job):
            assert job.parent==R and job.name in modal.NAMES
            resume.validate_lineage(job)
            verify(job)
            anchor(job)
        with patch.object(line,'inspect_transport',files),patch.object(two_batch,'check',check):
            yield


def dry(tag):
    assert re.fullmatch('canpack[0-9]{2}',tag)
    proof=modal.prepare(modal.HERE,False)
    root=R/tag;root.mkdir()
    with bindings():
        jobs=[root/k for k in modal.NAMES]
        for f in jobs:
            cfg=two_batch.bind(f,line.UUID)
            assert cfg['uuid']==resume.GPU and not (f/'launched.json').exists()
            assert cfg['conditions']==list(modal.GROUPS)
        x,y=[rows(z/'payload/probe.jsonl') for z in jobs]
        assert x==y[:4] and len(y)==128
        assert sha(jobs[1]/'payload/probe.jsonl')==proof['probe']
        out=dict(data=sha(modal.HERE/'locked.json'),transport=line.inspect_transport(),
                 payloads=[sha(p/'payload/bind.json') for p in jobs],training=0,dev=0,gpu=0,api=0)
        dump(root/'verified.json',out)
        print('Bound in offline folder only',tag)


def act(mode,tag,*jobs):
    hidden()
    assert re.fullmatch('line[0-9]{2}',tag) and int(tag[-2:])>=73
    assert (mode=='check' and not jobs) or (mode=='runs' and jobs==modal.NAMES)
    modal.prepare(modal.HERE,False)
    with bindings():
        assert read(R/'canpack01/verified.json')['transport']==line.inspect_transport()
        if mode=='runs':
            assert read(R/'depth_fit02/verified.json')['forward']==128
            assert read(R/'recall_fit02/returned.json')['exit']==0 and (R/'recall_fit02/verified.json').is_file()
        line.main(mode,tag,*jobs)


def launch(args):
    assert os.name=='nt' and args[0] in ('runs','check')
    s=datetime.datetime.now().astimezone().strftime('%H%M%S_%f')+'_modal'
    log=R/(s+'.log')
    with log.open('xb') as f:
        p=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m',__package__+'.modal_batch','dispatch',*args],
            stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW,
            env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1'})
    dump(R/(s+'.start.json'),dict(module='modal_batch',argv=args,pid=p.pid,log=str(log),expected=resume.GPU))
    print(p.pid,log)


if __name__=='__main__':
    operation,*args=sys.argv[1:]
    if operation=='dry':dry(*args)
    elif operation=='start':launch(args)
    elif operation=='dispatch':act(*args)
    else:raise ValueError(operation)
