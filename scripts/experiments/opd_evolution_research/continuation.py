"""Prepare matched natural continuations without answer choices or a forced opening phrase."""
from .common import *
def run(out,context,roles):
    view=rows(use(context,'tasks.jsonl'))
    r0=read(use(context,'info.json'));r=read(use(roles,'info.json'));assert r['bank']==r0['bank']
    tasks=[]
    for x in view:
        for k,cut in x['cuts'].items():
            if k=='empty':continue
            tasks.append(dict(idx=x['idx'],q=x['q'],u=x['u'],source=x['source'],k=k,prefix=cut,
                prompts={a:x['prompts'][a] for a in 'PNM'}))
    assert len(tasks)==96 and len(set(t['q'] for t in tasks))==72
    tasks.sort(key=lambda t:-len(t['prompts']['M']['ids'])-len(t['prefix']))
    if len({t['k'] for t in tasks[:8]})<2:
        j=next(i for i,v in enumerate(tasks) if v['k']!=tasks[0]['k'])
        tasks[7],tasks[j]=tasks[j],tasks[7]
    assert len({t['k'] for t in tasks[:8]})==2
    info=dict(origin=context,roles=roles,scope='continuation',conditions=list('PNM'),length=96,
         batch=8,penalty=1.,planned_updates=0)
    lines(out/'tasks.jsonl',tasks)
    lines(out/'samples.jsonl',[{k:x[k] for k in ('idx','q','u','k','source')} for x in tasks])
    write(out/'info.json',info)
    print(info,len(tasks),len(tasks[0]['prefix'])+len(tasks[0]['prompts']['M']['ids']))
