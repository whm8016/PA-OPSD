"""Mask full tutor replies for math verification. Reference keys are on the host only."""
from .common import *
from collections import defaultdict
import random
def run(out,stage,names,reuse='none'):
    ref=read(use(stage,'info.json'))
    targets=names.split(',');assert len(set(targets))==len(targets)
    checks={x['q']:x for x in rows(use(ref['deploy'],'checks.jsonl'))}
    groups=defaultdict(lambda:defaultdict(list));total=0
    for x in rows(use(stage,'samples.jsonl')):
        variant=x['model']+'@'+x['field']
        if variant not in targets:continue
        total+=1
        if x['image']:continue
        groups[x['q']][x['contents']].append((variant,x))
    assert total==len(targets)*140 and len(groups)==len(checks)==63
    rng=random.Random(128603)
    seen={}
    if reuse!='none':
        for z in reuse.split(','):
            m=read(use(z,'info.json'))['mask']
            assert read(use(m,'info.json'))['deploy']==ref['deploy']
            for v in rows(use(z,'samples.jsonl')):
                pair=(v['tag'],v['why'])
                assert seen.setdefault((v['q'],v['text']),pair)==pair
    order=rng.sample(sorted(groups),len(groups));n=0;links=[];inputs=[];given=[]
    for no,q in enumerate(order):
        options={};t=groups[q];c=checks[q]
        for text in rng.sample(sorted(t),len(t)):
            options[str(n)]=text
            for label,v in t[text]:
                links.append(dict(code=str(n),idx=v['idx'],q=q,u=v['u'],label=label,arm='only',k='empty',
                               empty=v['empty'],ended=v['ended'],cluster=v['cluster']))
            if (q,text) in seen:
                tag,reason=seen[q,text]
                given.append(dict(code=n,tag=tag,why=reason))
            n+=1
        inputs.append(dict(no=no,q=q,question=c['question'],given='',witness=c['witness']+'。'+c['result']+'。'+c['warning'],answers=options))
    assert len(links)==len(targets)*86
    lines(out/'samples.jsonl',inputs);lines(out/'key.jsonl',links)
    lines(out/'previous.jsonl',given)
    known={z['code'] for z in given}
    subset=[dict(v,answers={k:t for k,t in v['answers'].items() if int(k) not in known}) for v in inputs]
    lines(out/'unread.jsonl',[v for v in subset if v['answers']])
    info=dict(stage=stage,deploy=ref['deploy'],contexts=len(inputs),total=len(links),different=n,sha=sha(out/'samples.jsonl'),
              reuse=reuse,known=len(given),targets=targets)
    write(out/'info.json',info);print(info)
