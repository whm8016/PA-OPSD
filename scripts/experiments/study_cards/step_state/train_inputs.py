"""Prepare training tasks without sending identifiers or any held-out labels to the GPU."""
from .coach import annotated,render,Tokenizer,TOKEN
from .io import rows,lines,use,read,write,sha
from .panel import h
from . import ROOT,DIR

SEEDS=[42,314,2026]
ARMS={'ce':(1.,'gold'),'off':(.5,'base'),'live':(.5,'live'),'pure':(0.,'live')}
def training(x,tok,rev,experience=None):
    a=render(tok,x,rev,'public')
    b=render(tok,x,rev,'teacher')
    label=x['code']
    if rev:label=label[0]+label[1:][::-1]
    part=dict(i=x['i'],order=int(rev),arm='fit',student=a,teacher=b,label=label)
    if experience:
        for k,v in experience.items():part[k]=render(tok,x,rev,'teacher',v(x,rev))
    return part

def run(out,source,gate):
    students=annotated(source)
    ok=read(use(gate,'verified.json'))
    m=read(use(gate,'metrics.json'))
    assert ok['eligible'] and m['arms']['teacher']['both']>m['n']/2
    assert read(use('prompt02','checks.json'))['prompts']==sha(DIR/'coach.py')
    tok=Tokenizer.from_file(str(TOKEN))
    pool=sorted([r for r in students if r['part']=='fit'],key=lambda x:h('fit'+str(x['i'])))
    assert len(pool)==289
    fit=pool[:288]
    discuss=[x for x in students if x['part']=='discover']
    assert len(discuss)==53 and not {x['u'] for x in fit}&{x['u'] for x in discuss}
    train=[training(x,tok,bool(h('rev'+str(x['i']))%2)) for x in fit]
    assert len({x['i'] for x in train})==288
    tasks=[]
    for x in discuss:
        for rev in (0,1):tasks.append(render(tok,x,rev,'public'))
    lines(out/'discover.jsonl',tasks)
    lines(out/'samples.jsonl',train)
    cfg=dict(plans=[sha(ROOT/k) for k in ('一代训练约定.md','教学动作约定.md')],source=source,gate=gate,hash=sha(use(source,'samples.jsonl')),
       fit=288,people=len(set(x['u'] for x in fit)),discovery=len(discuss),seeds=SEEDS,arms=ARMS,prompt=sha(DIR/'coach.py'),
       maxlen={r:max(len(e[r]['ids']) for e in train) for r in ('student','teacher')},batch=4,lr=1e-4,rank=4)
    for seed in SEEDS:
        data=sorted(train,key=lambda x:h(str(seed)+'/'+str(x['i'])))
        lines(out/f'seed{seed}.jsonl',data)
    write(out/'checks.json',cfg);print(cfg)
