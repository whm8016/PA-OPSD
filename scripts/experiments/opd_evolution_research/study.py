"""Launch the audited V3 branch. No parameter sweep. All selection inputs are training-side."""
import random
from .common import *
from .free import parent
from .ship import package
def schedule(tasks,seed,batch,epochs):
    rng=random.Random(seed)
    result=[]
    for ep in range(epochs):
        ids=rng.sample(sorted(x['idx'] for x in tasks),len(tasks))
        assert len(ids)%batch==0
        for j in range(0,len(ids),batch):
            result.append(dict(epoch=ep,ids=ids[j:j+batch],draw=rng.randrange(1,2**30)))
    return result
def run(out,freeze,gate,phase,mode,seed,pilot='none',experience='none'):
    pin=read(use(freeze,'ready.json'));assert pin['ok']
    decision=gate
    selection=read(use(decision,'decision.json'))
    assert not selection['pending'] and selection['plan']==sha(ROOT/'两代试训约定.md')
    gate=selection['gate']
    ready=read(use(gate,'gate.json'))
    assert ready['eligible'] and ready['plan']==sha(ROOT/'核查完整起草.md')
    assert mode in ['short','formal'] and phase in ('first','second','material') and seed in ('42','314','2026')
    training=pin['stage']
    source=read(use(training,'info.json'))
    assert source['panel']==ready['panel'] and pin['examples']==sha(use(training,'tasks.jsonl'))
    inputs=rows(use(training,'tasks.jsonl'))
    roles=read(use(source['roles'],'info.json'));assert sorted(x['idx'] for x in inputs)==roles['fit']
    if phase in ('first','material'):
        if phase=='material':
            from .materials import control,PLAN
            inputs=control(experience,training,freeze,decision)
            arms=['fixed','live']
        else:arms=['ce','fixed','live']
        start=parent()
        for x in inputs:x['teachers']=dict.fromkeys(arms,x.pop('teacher'))
    else:
        arms=['continue','neutral','lesson']
        xp=read(use(experience,'admit.json'))
        assert xp['eligible'] and xp['gate']==gate and xp['freeze']==freeze and xp['seed']==seed
        start=xp['parent']
        teas={r['idx']:r['teachers'] for r in rows(use(experience,'teaching.jsonl'))}
        for x in inputs:
            t=teas[x['idx']];assert x.pop('teacher')==t['continue']
            assert len(t['neutral']['ids'])==len(t['lesson']['ids'])
            x['teachers']=t
    batch=4;epochs=1
    order=schedule(inputs,int(seed)+(10000 if phase=='second' else 0),batch,epochs)
    short=mode=='short'
    if short:order=order[:2]
    active=set(i for block in order for i in block['ids'])
    tasks=[dict(x,id=None) for x in inputs if x['idx'] in active]
    assert len(tasks)==(8 if short else 32)
    folder=ROOT/freeze/'flat'
    for f,h in pin['files'].items():assert sha(folder/f)==h
    assert sha(folder/'tutor_steps.py')==sha(out/'code/tutor_steps.py')
    assert sha(folder/'free_gpu.py')==sha(out/'code/free_gpu.py')
    assert sha(folder/'gpu_shared.py')==sha(DIR.parent/'study_cards/math_teacher/gpu_shared.py')
    spec=dict(freeze=freeze,decision=decision,gate=gate,scope='tutor_steps',mode=mode,phase=phase,arms=arms,lr=5e-5,clip=1.,ce=.5,
         teacher_mode=ready['teacher'],batch=batch,cap=224,epochs=epochs,order={seed:order},parents={seed:start},
         policy_seed=seed,planned_updates=len(order)*len(arms),pilot=pilot,entry='cycles.py tutor-steps',
         source=training,experience=experience,proof=sha(use(freeze,'ready.json')),plan=sha(ROOT/'两代试训约定.md'))
    if phase=='material':
        spec['material_plan']=sha(ROOT/PLAN)
        if not short:
            m=read(use(pilot,'verified.json'))
            align=read(use(experience,'info.json'))
            assert m['phase']=='material' and m['mode']=='short' and m['seed']==seed and align['refs'][seed] and m['material_checked'] and m['material_plan']==spec['material_plan']
    if not short:
        check=read(use(pilot,'verified.json'))
        assert check['mode']=='short' and check['ok'] and check['phase']==phase and check['gate']==gate
        prev,_,_,_=audit_gpu(check['stage'])
        for m in ('lr','clip','ce','teacher_mode','batch','cap','phase','entry','proof','decision','plan','arms','experience','source'):
            assert spec[m]==prev[m],m
        if prev['policy_seed']==seed:
            assert prev['order'][seed]==order[:2] and prev['parents']==spec['parents']
    attachments={k:folder/k for k in ['cycles.py','v3.py','train.py','lib.py']}
    package(out,tasks,spec,['tutor_steps.py','free_gpu.py'],'cycles.py tutor-steps',7200,attachments=attachments)
