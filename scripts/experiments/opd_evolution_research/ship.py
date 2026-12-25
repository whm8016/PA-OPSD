"""Public packet, checksummed upload and exclusive GPU lease inside an isolated directory."""
import re,os,shutil,time,subprocess as sp,ctypes
from .common import *
from .access import ship,WHERE,ADAPTER,PY,MODEL,PIN,snapshot,storage,identity,ssh,GPU
def package(out,tasks,spec,workers,cmd,timeout,access='access01',attachments=None):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    pre=read(use(access,'ready.json'))
    assert pre['host']==GPU and read(use(access,'echo_check.json'))['roundtrip']
    assert pre['snapshot']==parent_check() and pre['base']==read(PIN)['verified']
    p=out/'payload';p.mkdir()
    lines(p/'tasks.jsonl',tasks)
    lines(out/'samples.jsonl',[{k:v for k,v in r.items() if k in ('idx','q','u','source','id','role','split','part','order','arm')} for r in tasks])
    lib=DIR.parent/'study_cards/math_teacher/gpu_shared.py'
    gpu=BASE/'math_state_20261218_r1/autodl01/gpu.py'
    assert sha(lib)=='12bafcec5e6858511cf3ef63c29519c041d17e21305a4cf8af966d762d3edf6f'
    assert sha(gpu)=='110dc503ee9ab9b53e08a629a38d85bd963783f13c5949388ae65502629d59bc'
    for a,b in {'base.sha':use(access,'base.sha'),'pin.json':PIN,'gpu_shared.py':lib,'gpu.py':gpu,
        **{k:out/'code'/k for k in workers},**(attachments or {})}.items():
        assert Path(a).name==a and not (p/a).exists()
        shutil.copyfile(b,p/a)
        if a.endswith('.py'):compile((p/a).read_text('utf8'),a,'exec')
    # 'steps' in the access roundtrip is always 0. It cannot describe a training stage.
    assert pre.pop('steps')==0 and type(spec['planned_updates']) is int and spec['planned_updates']>=0
    write(p/'bind.json',dict(**pre,stage=out.name,seed=1218,size=len(tasks),spec=sha(out/'config.json'),**spec,
          files={x.name:sha(x) for x in p.iterdir()}))
    assert read(p/'bind.json')['api']==0
    ship.WHERE=WHERE
    # ship.launch also takes the legacy lock shared with two other branches.
    # This extra lock is the project-wide one. The shell never queues a second launch.
    guard='flock -n -E 96 "$HOME/opsd-bupt/experiment-gpu.lock" '
    for i in range(121):
        check=snapshot()
        with (out/'availability.jsonl').open('a',encoding='utf8') as f:print(json.dumps(check),file=f)
        if check['idle']:break
        if i%5==0:print('Waiting for shared GPU',check['remote'][:240],flush=True)
        time.sleep(10)
    write(out/'queue.json',check);print(check,flush=True)
    if not check['idle']:raise RuntimeError('No launch: visible GPU process, queued task or occupied lock')
    assert check['free']['C:/']>8*2**30 and check['free']['D:/']>2**24
    dest=ship.launch(out,p,guard+PY+' -B -u '+cmd+' '+MODEL+' '+ADAPTER,timeout)
    assert storage()['C:/']>6*2**30
    ship.collect(out,dest,timeout)
def run(out,panel,mode,gate=None,teacher='joint'):
    assert teacher in ('joint','base')
    full=rows(use(panel,'tasks.jsonl'));info=read(use(panel,'info.json'))
    assert mode in ['pilot','full']
    if mode=='pilot':tasks=full[:len(info['pilot'])]
    else:
        ready=read(use(gate,'verified.json'))
        assert ready['mode']=='pilot' and ready['worker']==sha(out/'code/probe_gpu.py')
        assert ready['panel']==sha(use(panel,'tasks.jsonl')) and ready['ok']
        assert ready.get('teacher_mode','joint')==teacher
        tasks=full
    assert [r['idx'] for r in tasks[:len(info['pilot'])]]==info['pilot']
    arms=info.get('runs',list('PNMS'))
    assert arms in [list('PNMS'),list('PNM')]
    if 'runs' in info:assert teacher==info['teacher_mode']
    spec=dict(mode=mode,conditions=arms,panel=sha(use(panel,'tasks.jsonl')),pilot=gate,
       planned_updates=0,origin=panel,scope='teacher_replay',teacher_mode=teacher)
    package(out,tasks,spec,['probe_gpu.py'],'probe_gpu.py',1800)
