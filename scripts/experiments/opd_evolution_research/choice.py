"""Operationalize the pre-recorded choice of frozen model. No tuning on the 22 or the 140."""
from .common import *
def summarize(gate):
    g=read(use(gate,'gate.json'))
    data=rows(use(gate,'samples.jsonl'))
    rows0=[]
    for a in 'PNM':
        sub=[x for x in data if x['arm']==a]
        assert len(sub)==32 and all(x['k']=='empty' for x in sub)
        rows0.append(dict(group=a,gate=gate,teacher=g['teacher'],**g['result'][a],
                  mastery=sum('掌握' in x['text'] for x in sub),chars=sum(len(x['text']) for x in sub)))
    return g,rows0
def run(out,joint,base,analysis='none'):
    j,jr=summarize(joint);b,br=summarize(base)
    assert j['teacher']=='joint' and b['teacher']=='base' and j['eligible'] and jr[-1]['mastery']==20
    assert rows(use(j['panel'],'tasks.jsonl'))==rows(use(b['panel'],'tasks.jsonl'))
    assert j['plan']==b['plan']==sha(ROOT/'核查完整起草.md')
    ready=b['eligible'] and all(br[-1][f]<=jr[-1][f] for f in ['error']) and br[-1]['ok']>=jr[-1]['ok'] and br[-1]['mastery']<jr[-1]['mastery']
    choice=joint;pending=False
    if ready:
        if analysis=='none':pending=True;choice=None
        else:
            cfg=read(ROOT/analysis/'config.json')
            assert cfg['module']=='score'
            prior=read(use(cfg['args'][0],'verified.json'))
            assert prior['teacher_mode']=='base' and prior['mode']=='full'
            a=read(use(analysis,'analysis.json'))['全部']
            if all(a[k]['mean']['margin']>0 and a[k]['mean']['right']>0 for k in ('MP','MN')):choice=base
    lines(out/'samples.jsonl',jr+br)
    result=dict(gate=choice,base_math=ready,base_probe=analysis,pending=pending,api=0,steps=0,plan=sha(ROOT/'两代试训约定.md'))
    write(out/'decision.json',result)
    print(result)
    for x in jr+br:print(x['teacher'],x['group'],*[x[k] for k in ['ok','error','mastery','capped','answer']])
