"""Use the existing pinned BUPT transport. One stage per command. Never powers off."""
from .common import *
from .access import remote,ship,LOCATION,snapshot
import shutil,subprocess as sp,time
from ...study_cards.math_teacher.support import bind
from ...study_cards.step_state import DIR as OLD
from ...study_cards.step_state import PRIOR as PREV

def sources():
    return {'policy_gpu.py':OLD/'policy_gpu.py','gpu.py':PREV/'autodl01/gpu.py','probe_gpu.py':DIR/'probe_gpu.py'}

def run_payload(out,pre,spec,tasks,files,cmd,limit):
    setup=read(use(pre,'ready.json'))
    assert setup['console']==0 and setup['roundtrip'] and setup['gpu']==remote.GPU
    assert setup['ssh']==sha(remote.transfer.__file__) and setup['app']==sha(ship.__file__)
    assert setup['base']==read(PREV/'autodl01/pin.json')['verified']
    assert sha(files['gpu.py'])==read(PREV/'autodl01/inputs.json')['worker']
    payload=out/'payload';payload.mkdir()
    src=dict(files,**{'base.sha':use(pre,'base.sha'),'pin.json':PREV/'autodl01/pin.json'})
    for key,path in src.items():shutil.copyfile(path,payload/key)
    lines(payload/'tasks.jsonl',tasks)
    lines(out/'samples.jsonl',[{k:v for k,v in t.items() if k in ['u','i','q','cluster','s','role_id','id']} for t in tasks])
    spec=dict(spec,api=0,base=setup['base'],seed=1218,n=len(tasks),
              plan=sha(ROOT/'研究约定.md'),src={k:sha(payload/k) for k in files})
    bind(out,spec)
    # A different session can acquire the card between a queue check and upload.
    # Wait here in this foreground job, retaining both nonblocking launch locks.
    for attempt in range(91):
        check=snapshot()
        with (out/'availability.jsonl').open('a',encoding='utf8') as f:
            print(json.dumps(check,ensure_ascii=False),file=f)
        if check['idle'] or attempt==90:break
        time.sleep(15)
    write(out/'queue.json',check)
    assert check['idle'] and check['free']['C:/']>3*2**30 and check['free']['D:/']>2**25
    # math_teacher's launch lock spans its children. The additional lock is shared with other scripts.
    ship.WHERE=LOCATION
    command='flock -n "$HOME/opsd-bupt/experiment-gpu.lock" '+cmd
    dest=ship.launch(out,payload,command,limit)
    ship.collect(out,dest,limit)

def run(out,pre,panel,mode,ok=''):
    assert mode in ('smoke','probe')
    cfg=read(use(panel,'verified.json'))
    assert cfg['plan']==sha(ROOT/'研究约定.md')
    tasks=rows(use(panel,'fit_one.jsonl'))
    assert len(tasks)==119 and all(t['s']=='fit' for t in tasks)
    files=sources()
    if mode=='smoke':
        tasks=tasks[:4]
    else:
        proof=read(use(ok,'verified.json'))
        assert proof['mode']=='smoke' and proof['n']==4 and proof['pass']
        assert proof['src']=={f:sha(k) for f,k in files.items()} and proof['panel']==panel
    spec=dict(mode=mode,views=['P','N','W','M'],batch=4,panel=panel)
    run_payload(out,pre,spec,tasks,files,remote.PY+' -u probe_gpu.py '+remote.MODEL,900 if mode=='smoke' else 2400)

def verify(folder):
    receipt=read(use(folder,'returned.json'))
    assert receipt['exit']==0 and receipt['archive']==sha(use(folder,'return.tar'))
    d=ROOT/folder
    assert all(sha(d/k)==v for k,v in receipt['files'].items())
    p=d/'payload';r=d/'result'
    spec=read(p/'bind.json');done=read(r/'done.json');cfg=read(r/'config.json')
    assert all(sha(p/k)==v for k,v in spec['files'].items())
    assert cfg['bind']==sha(p/'bind.json') and spec['api']==cfg['api']==done['api']==0
    assert spec['base']==done['base'] and read(r/'status.json')['status']=='done'
    return p,r,spec,done
