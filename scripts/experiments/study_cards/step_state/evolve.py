"""Revisit the same 96 training examples in the opposite order. No validation example enters training."""
from .train_inputs import training,SEEDS
from .experience import hint,where,FORBID,PATTERNS
from .io import sha,write,read,use,rows,lines
from .coach import annotated,Tokenizer,TOKEN
from .panel import h
from . import DIR,ROOT

PLANS=['二代训练预算.md','经验筛选约定.md','一代训练约定.md']
def train2(tok,x,rev,cue,neutral,include):
    extra={}
    if cue:
        extra['blank']=lambda r,b:hint(r,b,cue,neutral)
        if include:extra['note']=lambda r,b:hint(r,b,cue,PATTERNS)
    r=training(x,tok,rev,extra)
    if cue and include:assert len(r['note']['ids'])==len(r['blank']['ids'])
    mask=[[False]*3 for _ in range(3)]
    if cue:
        for j,active in enumerate(where(x,cue)[::(-1 if rev else 1)],start=1):
            if active:
                for t in FORBID[cue]:mask[j][t]=True
            assert not mask[j][int(r['label'][j])]
    r['forbid']=mask
    return r

def run(out,first,screen):
    old=read(use(first,'checks.json'));accepted=read(use(screen,'verified.json'))
    lessons=read(use(accepted['lesson'],'lessons.json'))
    key=accepted['guard'];note=accepted['note']
    assert note==None or note==key
    assert lessons['source']==old['source'] and lessons['sha']==sha(DIR/'experience.py')
    fitted=rows(use(first,'samples.jsonl'))
    ids=sorted(fitted,key=lambda x:h('again'+str(x['i'])))[:96]
    cases={x['i']:x for x in annotated(old['source']) if x['part']=='fit'}
    tok=Tokenizer.from_file(str(TOKEN))
    tasks=[train2(tok,cases[x['i']],1-x['order'],key,lessons['control'],bool(note)) for x in ids]
    assert len(tasks)==96 and len(set(x['i'] for x in tasks))==96
    arms={'continuation':(.5,'live'),'replay':(1.,'gold'),'reset':(.5,'live')}
    guides={}
    if key:
        arms.update(blank=(.5,'live'),guard=(.5,'live'))
        guides.update(blank='blank',guard='blank')
    if note:
        arms['note']=(.5,'live');guides['note']='note'
    for seed in SEEDS:
        data=sorted(tasks,key=lambda x:h('next'+str(seed)+'/'+str(x['i'])))
        lines(out/f'seed{seed}.jsonl',data)
        if key:assert any(any(any(r) for r in e['forbid']) for e in data[:4])
    lines(out/'samples.jsonl',tasks)
    lines(out/'discover.jsonl',rows(use(first,'discover.jsonl')))
    checks=dict(source=old['source'],seeds=SEEDS,source_train=first,screen=screen,key=key,note=note,arms=arms,
        guide=guides,batch=4,rank=4,lr=.00005,prompt=sha(DIR/'coach.py'),plans=[sha(ROOT/k) for k in PLANS],
        n=len(tasks),people=len({cases[x['i']]['u'] for x in tasks}),
        triggered=sum(any(any(r) for r in e['forbid']) for e in tasks),positions=sum(sum(any(r) for r in e['forbid']) for e in tasks))
    write(out/'checks.json',checks);print(checks)
