"""Original numerical path versus the new path. Never mix optional reading of legacy train artifacts with J."""
from .common import *
from . import handoff_replay as old
from .ship import package
from statistics import mean
import math,tarfile

SEAL='68c379bf734e7ddb200e4cb0ce29fc8ac651021d6963530b62acbeb2eb77c00d'
MATH='6208c48ebf4ab87f64c427ad223cc2b0910b4fcaf38777d8950beec8aae0a2a3'
CODE='48aeac8b39ab03cb7e4693d16dd25932c4d0c17892107b9daf761f423bef91ed'
def packages():
    plan=old.HAND.parent/'pilot_plan01/payload'
    math=old.HAND.parent/'pilot_math02/payload'
    for source,key,mode in ((plan,SEAL,'plan'),(math,MATH,'math')):
        assert sha(source/'spec.json')==key
        cfg=read(source/'spec.json')
        assert all(sha(source/k)==v for k,v in cfg['files'].items())
        assert cfg['mode']==mode and cfg['split']=='train' and cfg['adapter']==START
        assert cfg['seed']==1218 and cfg['files']['old.tgz']==CODE and not cfg['training']
        assert cfg['files']['worker.py']=='e03fcfdd3c07e2b2ba0a3191546ebb31ec3e6e06673174d89e25c95cdac3686c'
    with tarfile.open(plan/'old.tgz') as tt:
        src=tt.extractfile('scripts/experiments/diagnosis_probe/train_official_labels.py').read()
        assert hashlib.sha256(src).hexdigest()=='7549d55df28b7560a03c6f229ae085a33cacb67c874905643941800f8ab1565a'
        assert all(t in src for t in (b'load_in_4bit=True',b'bnb_4bit_quant_type="nf4"',b'bnb_4bit_use_double_quant=True'))
    return {'legacy_plan.py':plan/'worker.py','old.tgz':plan/'old.tgz'},rows(plan/'tasks.jsonl')

def cases():
    f,tasks=packages()
    x,y,_,_,_,_=old.load_source()
    assert len(tasks)==36
    sealed=rows(use('received01','tasks.jsonl'))
    ready=[]
    for t,u,v in zip(sealed,x,y,strict=True):
        assert t['prompt']==u['input_ids'] and t['options']==u['options']
        i,=[j for j,p in enumerate(tasks) if p['ids']==t['prompt']]
        group=tasks[i//4*4:i//4*4+4]
        assert len(group)==4 and group[i%4]['options']==t['options']
        rows0=[dict(ids=q['ids'],options=q['options']) for q in group]
        assert all(len(h['options'])==5 for h in rows0)
        ready.append(dict(**t,row=i%4,batch=rows0,frozen=v['trajectory']))
    return f,ready
def send(out,variant,mode,gate=None):
    f,tasks=cases()
    assert mode in ('pilot','full') and variant in ('nf4','bf16')
    fixed=sha(use('received01','tasks.jsonl'))
    assert sha(out/'code/handoff_gpu.py')==read(use('received01','sealed.json'))['worker']
    if mode=='full':
        x=read(use(gate,'verified.json'))
        assert x['mode']=='pilot' and x['ok'] and x['variant']==variant and x['task_sha']==fixed
        for k in ('reconstruct_gpu.py','handoff_gpu.py','reconstruct.py'):assert x['code'][k]==sha(out/'code'/k)
    else:assert gate is None
    spec=dict(planned_updates=0,variant=variant,teacher_mode='joint',mode=mode,gate=gate,
              scope='numerical_reconstruction',source=old.SEAL,task_sha=fixed,plan_sha=SEAL,math_sha=MATH)
    package(out,tasks[:2 if mode=='pilot' else 6],spec,['reconstruct_gpu.py','handoff_gpu.py'],
            'reconstruct_gpu.py',1200,attachments=f)

def verify(out,stage):
    spec,r,cfg,z=audit_gpu(stage);typ=spec['variant'];mode=spec['mode']
    assert spec['scope']=='numerical_reconstruction' and z['unchanged'] and z['teacher']==spec['snapshot']
    assert cfg['trainable']==z['updates']==spec['planned_updates']==0 and cfg['dtype']==typ
    assert cfg['adapter_tensors']==392 and not cfg['training'] and cfg['attention']=='sdpa'
    if typ=='nf4':assert cfg['quantized']==196 and cfg['compute_dtype']=='bf16'
    assert spec['task_sha']==sha(use('received01','tasks.jsonl'))
    assert spec['source']==old.SEAL and spec['plan_sha']==SEAL and spec['math_sha']==MATH
    files,source=cases();assert all(spec['files'][k]==sha(v) for k,v in files.items())
    n=spec['size'];assert n==z['n']==(2 if mode=='pilot' else 6)
    assert rows(ROOT/stage/'payload/tasks.jsonl')==source[:n]
    code={f:sha(ROOT/stage/'code'/f) for f in ('reconstruct_gpu.py','handoff_gpu.py','reconstruct.py')}
    assert all(sha(out/'code'/f)==h for f,h in code.items())
    a,b,c,d,_,_=old.load_source();ref=rows(use('received01','samples.jsonl'))
    obs=[];equ=[];errors=[];agreement=[]
    for i,(x,rec) in enumerate(zip(source[:n],rows(r/'reply.jsonl'),strict=True)):
        assert x['idx']==rec['idx']==i and b[i]['trajectory']==rec['frozen']==x['frozen']
        for k in ('group','single'):
            t=rec[k]
            assert decode(t['tokens'])==t['choice'] and len(t['tokens'])==len(t['trace'])==5
            for j,w in enumerate(t['trace']):
                op=x['options'][j];assert w['options']==op and w['position']==len(x['prompt'])-1+j
                assert w['arg']==t['tokens'][j]==op[w['logits'].index(max(w['logits']))]
                legal=w['top'] in op
                loss=abs(w['mass']-b[i]['legal_mass'][j])
                if k=='group':errors.append(loss)
                obs.append(dict(idx=i,width=k,slot=j,actual=t['tokens'][j],wanted=x['frozen'][j],legal=legal,
                    legal_equal=legal==b[i]['accepted_mask'][j],mass=w['mass'],delta=loss,
                    prefix_match=t['tokens'][:j]==x['frozen'][:j]))
            agreement.append(dict(idx=i,width=k,choice=t['choice'],recorded=b[i]['choice'],same=t['tokens']==x['frozen']))
        for arm,v in zip(old.CONDS,rec['scores'],strict=True):
            w=d[ref[i]['id'],arm];j=ref[i]['answer'];lp=v['lp'];k=v['divergence']
            assert v['start']==w['start'] and v['stop']==w['stop_exclusive'] and len(lp[j])==len(lp[1-j])==w['targets']
            assert k==next(i0 for i0,(va,vb) in enumerate(zip(c[i]['correct_ids'],c[i]['foil_ids'])) if va!=vb)
            right=sum(lp[j]);wrong=sum(lp[1-j]);margin=right-wrong;first=lp[j][k]-lp[1-j][k]
            errors.extend([abs(margin-w['margin']),abs(first-w['first'])])
            equ.append(dict(idx=i,arm=arm,start=v['start'],stop=v['stop'],right=right,wrong=wrong,
                         margin=margin,first=first,p=1/(1+math.exp(-margin)),original=w['margin']))
    assert len(obs)==10*n and len(equ)==3*n and all(math.isfinite(z) for z in errors)
    lines(out/'samples.jsonl',equ);lines(out/'actions.jsonl',obs);lines(out/'agreement.jsonl',agreement)
    summary={arm:dict(wins=sum(t['margin']>0 for t in equ if t['arm']==arm),
        mean_margin=mean(t['margin'] for t in equ if t['arm']==arm)) for arm in old.CONDS}
    details={h:dict(agreement=sum(t['same'] for t in agreement if t['width']==h),
        forced=sum(not t['legal'] for t in obs if t['width']==h),
        mass=[mean(t['mass'] for t in obs if t['width']==h and t['slot']==j) for j in range(5)]) for h in ('group','single')}
    print(typ,'max error',max(errors),details,summary,flush=True)
    if typ=='nf4':
        assert all(x['same'] for x in agreement if x['width']=='group')
        assert all(v['legal_equal'] for v in obs if v['width']=='group')
        assert max(errors)<1.e-5
    if mode=='full':
        refstage=spec['gate']
        assert rows(use(refstage,'samples.jsonl'))==equ[:6] and rows(use(refstage,'actions.jsonl'))==obs[:20]
    write(out/'verified.json',dict(ok=True,source=stage,variant=typ,mode=mode,code=code,task_sha=spec['task_sha'],
        api=0,steps=0,n=n,summary=summary,details=details,max_error=max(errors)))
def run(out,op,*args):
    {'ship':send,'verify':verify}[op](out,*args)
