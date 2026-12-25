"""Expose only new training-side drafts. No experience from evaluation inputs."""
from .common import *
import random
def run(out,stage,arm='live'):
    assert arm in ('live','fixed')
    cfg=read(use(stage,'verified.json'))
    assert cfg['mode']=='formal' and cfg['phase']=='first' and cfg['ok']
    pin,r,_,_=audit_gpu(cfg['stage'])
    source=read(use(pin['source'],'info.json'))
    plan=read(use(source['roles'],'info.json'))
    fit=plan['fit'];assert len(fit)==32 and not set(fit)&set(plan['validation'])
    obs={x['idx']:x for x in rows(use(plan['bank'],'observations.jsonl'))}
    inputs={x['idx']:x for x in rows(use(pin['source'],'tasks.jsonl'))}
    raw=rows(r/'rollouts.jsonl');rng=random.Random(1218)
    selected=[v for v in raw if v['arm']==arm]
    assert sorted(x['idx'] for x in selected)==fit
    grouped=[];links=[];items=[]
    for n,v in enumerate(rng.sample(selected,len(selected))):
        i=v['idx'];q=obs[i]
        assert v['prompt']==inputs[i]['public']['ids'] and v['teacher']==inputs[i]['teacher']['ids']
        expected=v['student'] if arm=='live' else pin['parents'][cfg['seed']]['weights']
        assert v['generator']==expected and v['key']==arm+'_'+cfg['seed']
        text=v['content']
        grouped.append(dict(no=n,q=q['q'],question=q['question'],given='',witness=q['annotation']['witness'],answers={str(n):text}))
        links.append(dict(code=str(n),idx=i,k='empty',arm='M',label=v['key'],u=v['u'],q=v['q'],cluster=q['cluster'],
                      ended=v['ended'],empty=not text.strip()))
        items.append(dict(code=n,idx=i,q=v['q'],u=v['u'],ended=v['ended'],step=v['step'],student=v['student'],
                   tokens=v['tokens'],content=text,teacher_logp=v['teacher_logp'],student_logp=v['student_logp']))
    lines(out/'samples.jsonl',grouped);lines(out/'key.jsonl',links);lines(out/'drafts.jsonl',items)
    write(out/'info.json',dict(stage=stage,bank=plan['bank'],roles=source['roles'],trial=cfg['stage'],seed=cfg['seed'],
           panel=source['panel'],contexts=len(selected),total=len(links),different=len(items),sha=sha(out/'samples.jsonl')))
    print('fit only',len(selected),'ended',sum(v['ended'] for v in selected))
