"""Isolate teacher notes from the student sampling policy with the original signed V3 worker."""
from .common import *
from .conditions import fill
from .study import schedule
PLAN='数学材料单变量约定.md'
def swap(t,group):
    p=t['public'];m=t['teacher'];n=group['prompts']['N']
    for k in ['idx','q','u']:assert t[k]==group[k]
    assert not group['prefix'] and p==group['prompts']['P'] and m==group['prompts']['M']
    assert len(m['ids'])==len(n['ids']) and len(n['ids'])+224<=4096
    assert n['messages']==fill(p['messages'],'',len(m['ids']))
    for z in (p,m,n):assert prompt(z['messages'])==z['ids']
    txt=lambda z:z['messages'][1]['content']
    assert txt(m).rsplit('\n',1)[0]==txt(n).rsplit('\n',1)[0]
    assert txt(m).splitlines()[-1]!=txt(n).splitlines()[-1]
    assert txt(n).startswith(txt(p)+'\n') and t['example'] not in txt(n)
    return dict(t,teacher=n)

def prepare(out,one,two):
    ref={};records=[];plan=sha(ROOT/PLAN)
    for stage in (one,two):
        v=read(use(stage,'verified.json'))
        assert v['ok'] and v['mode']=='formal' and v['phase']=='first' and v['updates']==24 and v['teacher_mode']=='joint'
        seed=v['seed'];assert seed not in ref
        pin,r,c,d=audit_gpu(v['stage'])
        assert pin['order']=={seed:schedule(rows(use(pin['source'],'tasks.jsonl')),int(seed),4,1)}
        assert pin['entry']=='cycles.py tutor-steps' and pin['files']['tutor_steps.py']==sha(out/'code/tutor_steps.py')
        ref[seed]=stage
        src=pin['source'];origin=rows(use(src,'tasks.jsonl'));group=read(use(src,'info.json'))['panel']
        table=rows(use(group,'tasks.jsonl'));assert len(origin)==len(table)==32
        if not records:
            records=[swap(x,y) for x,y in zip(origin,table,strict=True)]
            main=pin
        else:
            assert all(main[k]==pin[k] for k in ('source','parent','snapshot','decision','entry','proof','gate','lr','ce','cap','batch'))
            assert all(swap(x,y)==z for x,y,z in zip(origin,table,records,strict=True))
        sent=rows(ROOT/v['stage']/'payload/tasks.jsonl')
        for x,t in zip(origin,sent,strict=True):
            z=dict(x,id=None);m=z.pop('teacher')
            assert t==dict(z,teachers=dict.fromkeys(('ce','fixed','live'),m))
    assert sorted(ref)==['314','42']
    lines(out/'samples.jsonl',[dict(idx=x['idx'],q=x['q'],u=x['u'],m=len(x['teacher']['ids']),n=len(y['teacher']['ids']),
        p=len(y['public']['ids']),target=len(x['target'])) for x,y in zip(origin,records,strict=True)])
    lines(out/'tasks.jsonl',records)
    cfg=dict(plan=plan,refs=ref,source=src,panel=group,checksum=sha(out/'tasks.jsonl'),n=len(records),
             freeze=main['freeze'],decision=main['decision'],gate=main['gate'],worker=main['files']['tutor_steps.py'],api=0,steps=0)
    write(out/'info.json',cfg)
    print(cfg)
def control(stage,source,freeze,decision):
    h=read(use(stage,'info.json'))
    assert h['source']==source and h['freeze']==freeze and h['decision']==decision and h['plan']==sha(ROOT/PLAN)
    f=use(stage,'tasks.jsonl');assert sha(f)==h['checksum']
    assert h['worker']==sha(DIR/'tutor_steps.py')
    a=rows(f);b=rows(use(source,'tasks.jsonl'));c=rows(use(h['panel'],'tasks.jsonl'))
    assert len(a)==32
    assert all(x==swap(y,z) for x,y,z in zip(a,b,c,strict=True))
    return a

def align_specimens(out,ref,w):
    v=read(use(ref,'verified.json'))
    assert v['phase']=='first' and w['phase']=='material' and v['mode']=='formal'
    assert all(v[k]==w[k] for k in ('freeze','teacher_mode','seed','gate','teacher','commit'))
    base,b,old,_=audit_gpu(v['stage']);now,n,cur,_=audit_gpu(w['stage'])
    assert now['material_plan']==sha(ROOT/PLAN)
    seed=w['seed']
    assert read(use(now['experience'],'info.json'))['refs'][seed]==ref
    assert all(now[k]==base[k] for k in ('source','snapshot','base','parent','parents','decision','entry','proof','policy_seed',
        'plan','lr','clip','ce','cap','batch','epochs','seed'))
    assert all(old[k]==cur[k] for k in ('seed','torch','peft','transformers','device','dtype','dropout','gen','trainable'))
    assert all(v==base['files'][k] for k,v in now['files'].items() if k!='tasks.jsonl')
    steps=(2 if w['mode']=='short' else 8)
    assert now['order'][seed]==base['order'][seed][:steps]
    former={(x['arm'],x['idx']):x for x in rows(b/'rollouts.jsonl')}
    samples=[]
    for z in rows(n/'rollouts.jsonl'):
        arm=z['arm'];x=former[arm,z['idx']]
        assert arm in ('fixed','live')
        assert all(x[k]==z[k] for k in ('arm','idx','q','u','prompt','seed','target','a','step','frozen','teacher_mode','offsets'))
        assert z['teacher']!=x['teacher'] and len(z['teacher'])==len(x['teacher'])
        same=x['tokens']==z['tokens']
        delta=None
        if arm=='fixed' or z['step']==1:
            assert same and x['generator']==z['generator']==v['teacher']
            if z['step']==1:
                assert all(z[k]==x[k] for k in ('student','student_logp','ce','ce_grad'))
            assert x['teacher_logp']!=z['teacher_logp']
            delta=sum(x['teacher_logp'])-sum(z['teacher_logp'])
        samples.append(dict(arm=arm,idx=z['idx'],q=z['q'],step=z['step'],same=same,
            M=len(x['tokens']),N=len(z['tokens']),teacher_difference=delta))
    assert len(samples)==steps*8
    m=rows(b/'steps.jsonl');t=rows(n/'steps.jsonl')
    for a in ('fixed','live'):
        oldstep,=[x for x in m if x['arm']==a and x['step']==1]
        newstep,=[x for x in t if x['arm']==a and x['step']==1]
        assert oldstep['before']==newstep['before'] and oldstep['after']!=newstep['after']
    lines(out/'material_pairs.jsonl',samples)
    cfg=dict(ref=ref,control=w['stage'],seed=seed,mode=w['mode'],plan=sha(ROOT/PLAN),n=len(samples),steps=0,api=0,ok=True,
             same={k:sum(x['same'] for x in samples if x['arm']==k) for k in ('fixed','live')})
    write(out/'material.json',cfg);print(cfg)
    return True
def run(out,task,*args):
    return dict(prepare=prepare)[task](out,*args)
