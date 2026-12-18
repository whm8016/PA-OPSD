"""Reuse signed BUPT connection, isolated run path, original no-shutdown launcher and checksum protocol."""
import os
from pathlib import Path
import ctypes,shutil
os.environ['TUTOR_CLAIMS_PORT']='21647'
from ..math_teacher import access,ship,support
from . import ROOT,DIR,PRIOR
from .io import read,write,sha,use,lines,rows
WHERE='opsd-bupt/runs/'+ROOT.name

def run(out):
    assert read(use('access01','access.json'))['same']
    # The original handshake and GPU UUID are pinned by access.run. Only change destination.
    access.WHERE=WHERE
    access.run(out)
    write(out/'samples.json',dict(samples=[],mode='transport',api=0))

def launch(out,folder,tasks,spec,files,command,timeout):
    ship.WHERE=WHERE
    pre=read(use('preflight01','ready.json'))
    p=out/'payload';p.mkdir()
    for name,src in files.items():
        shutil.copyfile(src,p/name)
    shutil.copyfile(use('preflight01','base.sha'),p/'base.sha')
    shutil.copyfile(PRIOR/'autodl01/gpu.py',p/'gpu.py')
    assert sha(p/'gpu.py')==read(PRIOR/'autodl01/inputs.json')['worker']
    pin=read(PRIOR/'autodl01/pin.json')
    assert pre['base']==pin['verified']
    write(p/'pin.json',pin)
    lines(p/'tasks.jsonl',tasks)
    lines(out/'samples.jsonl',[dict(i=r.get('i'),arm=r.get('arm'),order=r.get('order')) for r in tasks])
    spec=dict(spec,panel=sha(use(folder,'samples.jsonl')),api=0,stage=out.name,base=pre['base'],seed=1218)
    support.bind(out,spec)
    dest=ship.launch(out,p,command,timeout)
    ship.collect(out,dest,timeout)

def validate(folder):
    receipt=read(use(folder,'returned.json'));o=ROOT/folder
    assert receipt['archive']==sha(use(folder,'return.tar')) and receipt['exit']==0
    assert all(sha(o/k)==v for k,v in receipt['files'].items())
    p=o/'payload';s=read(p/'bind.json')
    assert all(sha(p/k)==v for k,v in s['files'].items())
    r=o/'result'
    cfg=read(r/'config.json');done=read(r/'done.json')
    assert read(r/'status.json')['status']=='done' and cfg['bind']==sha(p/'bind.json')
    assert cfg['api']==s['api']==done['api']==0
    return p,r,s,cfg,done
