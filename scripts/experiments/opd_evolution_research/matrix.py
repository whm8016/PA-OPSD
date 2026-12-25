"""Compile one cross of readouts. The unused longest public input fixes batch padding."""
from .common import *
from .free import parent
def views(d):
    pts=d['prompts']
    j=d['aliases']['J']
    return pts|{'J':pts[j],'X':pts['B' if j=='A' else 'A']}
def run(out,deploy,fields,*stages):
    ref=read(use(deploy,'info.json'))
    assert ref['public']==sha(use(deploy,'public.jsonl')) and ref['pre']==sha(ROOT/'部署读出约定.md')
    assert fields and len(set(fields))==len(fields) and set(fields)<=set('RIFHJXAB')
    bare=stages==('base',)
    if bare:stages=('origin',)
    models={};links={}
    for k in stages:
        if k=='origin':
            models[k]=parent();links[k]=k
            continue
        stage,_,subset=k.partition('.')
        prev=read(use(stage,'verified.json'))
        material=prev['phase']=='material'
        assert prev['mode']=='formal' and prev['ok'] and prev['updates']==(16 if material else 24)
        if material:
            from .materials import PLAN
            assert prev['material_checked'] and prev['material_plan']==sha(ROOT/PLAN) and read(use(stage,'material.json'))['ok']
        options=read(use(stage,'weights.json'))
        select=subset.split(',') if subset else list(options)
        for label in select:
            view=('n'+label if material else label)
            assert view not in models and options[label]['weights']==prev['models'][label]['end']
            if material:assert label in {'fixed_'+prev['seed'],'live_'+prev['seed']}
            models[view]=options[label];links[view]=stage
    assert models and len({v['weights'] for v in models.values()})==len(models)
    inp=[];brief=[]
    for raw in rows(use(deploy,'public.jsonl')):
        z=views(raw)
        parts={k:z[k] for k in fields}
        longest=max(z.values(),key=lambda a:len(a['ids']))
        parts['width']=longest
        assert all(prompt(p['messages'])==p['ids'] for p in parts.values())
        inp.append({k:raw[k] for k in ['idx','q','u','prefix','k']}|dict(prompts=parts))
        brief.append(dict(idx=raw['idx'],q=raw['q'],u=raw['u'],width=len(longest['ids'])))
    assert len(inp)==140 and len(brief[0])>0 and brief[0]['width']==ref['max_width']
    lines(out/'tasks.jsonl',inp);lines(out/'samples.jsonl',brief)
    write(out/'weights.json',models)
    plan=dict(scope='public',teacher_mode='base' if bare else 'joint',conditions=list(fields),batch=ref['batch'],length=ref['length'],planned_updates=0,
         penalty=ref['penalty'],deploy=deploy,origin=ref['public'],models=links,api=0,n=len(inp)*len(fields)*len(models))
    write(out/'info.json',plan);print(plan)
