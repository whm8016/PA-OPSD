"""Use the original deterministic joint42 engine and its verified checkpoints."""
import sys,shutil,time,re
from . import (R,SRC,J,JS,PRE,PIN,PRIOR,DEVICES,CFG,START,TEACHER,ARMS,CE,EOS,inputs,fixture,
               rows,read,sha,dump,lines,hidden)
from . import EXTENDED
from ..dk_teacher128.remote import connect,parent
from ..tutor_harness20.design import ids,encode

def plan():
    a,b,dev=inputs()
    for f,k in PIN.items(): assert sha(f)==k,f
    assert sha(JS/'gpu.py')==read(J/'plan.json')['gpu']
    assert sha(JS/'deterministic.py')==read(J/'protocol02.json')['source']
    for k in ('a','b'):
        assert sha(J/(k+'02')/'verified.json')==read(J/'formal_pair.json')['sha'][k]
    cfg=dict(prior=sha(J/'plan.json'),pre=sha(R/'预案.md'),seed=42,fit=[x['id'] for x in b],
        dev=[x['id'] for x in dev],pool=420,fit_qids=57,dev_qids=92,no_sealed=True,
        start=START,teacher=TEACHER,student_config=CFG,batch=4,steps=32,lr=5e-5,arms=ARMS,
        method='CE only vs 0.5 CE and 0.5 on-policy forward KL (first 8 x3)',demo_max=128,total_cap=1000,
        components={f.name:sha(f) for f in [JS/'gpu.py',JS/'deterministic.py',PRIOR/'learn.py',
                    PRE/'code.zip',SRC.parent/'paper21/train_ce.py']})
    cfg['arms']=list(ARMS)
    if not (R/'plan.json').exists():dump(R/'plan.json',cfg)
    assert read(R/'plan.json')==cfg
    return cfg

def package(job,arm,short,port):
    fit=fixture(arm)
    pl=plan()
    p=job/'payload'
    p.mkdir(parents=True)
    for x in (JS/'gpu.py',JS/'deterministic.py',PRE/'code.zip',J/'dev.jsonl'):
        shutil.copyfile(x,p/x.name)
    mode=arm in CE
    if mode:
        shutil.copyfile(PRIOR/'learn.py',p/'original.py')
        shutil.copyfile(SRC.parent/'paper21/train_ce.py',p/'learn.py')
        fit=[dict(id=x['id'],public=x['public'],prediction=x['prediction'],content=x['content'],
             gold=(g:=ids(x['content'])+[EOS]),keep=[1]*len(g)) for x in fit]
    else:
        shutil.copyfile(PRIOR/'learn.py',p/'learn.py')
    lines(p/'fit.jsonl',fit)
    assert all(len(encode(x['public']))+len(ids(x['content']))+1<=32768 for x in fit)
    for f in p.glob('*.py'):compile(f.read_text('utf8'),f.name,'exec')
    cfg=dict(arm='b',key=arm,ce_only=mode,deterministic=True,smoke=short,port=port,uuid=DEVICES[port],
             start=START,config=CFG,teacher=TEACHER,plan=sha(R/'plan.json'),sha={f.name:sha(f) for f in p.iterdir()})
    dump(p/'bind.json',cfg)
    return cfg

def launch(ctl,port,name):
    m=re.fullmatch(r'([a-z]+)_(smoke|fit)([0-9][0-9])',name)
    assert m
    arm,mode,num=m.groups()
    assert arm in EXTENDED
    short=mode=='smoke'
    s=ctl.ship
    j=R/name
    cfg=package(j,arm,short,port) if not j.exists() else read(j/'payload/bind.json')
    assert cfg['key']==arm and cfg['smoke']==short and cfg['uuid']==DEVICES[port] and cfg['plan']==sha(R/'plan.json')
    assert all(sha(j/'payload'/k)==h for k,h in cfg['sha'].items())
    if arm=='trim':
        extra=read(R/'targets/trim.json')
        assert extra['protocol']==sha(R/'长度补充.md') and extra['source']==sha(SRC/'trim.py')
    if arm in ('evolve','process'):
        from .focus import allowed
        allowed(arm)
    if not short:
        from .verify import verify
        pilot=R/(arm+'_smoke'+num)
        verify(pilot)
        assert read(pilot/'payload/bind.json')==dict(cfg,smoke=True)
    cmd=f'flock -n -E 96 "$HOME/opsd-bupt/experiment-{DEVICES[port]}.lock" {s.PY} -B -u deterministic.py {s.MODEL} {parent} {ctl.adapter}'
    if not (j/'launched.json').exists():
        while ctl.queue():
            print('queue busy',time.time())
            time.sleep(24)
        s.launch(j,j/'payload',cmd,7200)
    start=read(j/'launched.json')
    assert start['command']==cmd and start['remote']==s.WHERE+'/'+name and start['sha']==sha(j/'send.tgz')
    if not (j/'returned.json').exists():s.collect(j,start['remote'],7200)
    from .verify import verify
    verify(j)

def main(args):
    hidden()
    plan()
    port=int(args[0])
    assert read(R/f'live01_{port}.json')['verified']
    ctl=connect(R,port,DEVICES[port])
    for name in args[1:]:
        if name=='access':
            print('checked',port,ctl.queue())
        elif name=='yield_first':
            assert port==21592
            pending=R.parent/'correction22_20261220_r1/mix_smoke02'
            until=time.monotonic()+1800
            while pending.exists() and not (pending/'launched.json').exists() and time.monotonic()<until:
                print('yielding to previously queued technical run',time.time())
                time.sleep(25)
        else: launch(ctl,port,name)
if __name__=='__main__':main(sys.argv[1:])
