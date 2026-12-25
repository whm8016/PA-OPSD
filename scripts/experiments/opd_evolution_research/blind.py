"""Anonymize mathematical continuations by context, sharing exact duplicates."""
from collections import defaultdict
import random
from .common import *
def run(out,stage,bank='bank02'):
    checked=read(use(stage,'verified.json'))
    assert checked['ok'] and checked['mode']=='full'
    questions={v['idx']:v for v in rows(use(bank,'observations.jsonl'))}
    records=rows(use(stage,'samples.jsonl'))
    group=defaultdict(lambda:defaultdict(list))
    for r in records:
        x=questions[r['idx']]
        assert r['q']==x['q']
        group[(r['idx'],r['k'])][r['content']].append(r)
    rng=random.Random(101001)
    inputs=[];links=[];no=0
    for n,(i,k) in enumerate(sorted(group)):
        x=questions[i]
        g=group[i,k]
        perm=rng.sample(list(g),len(g));options={}
        for a,text in enumerate(perm):
            z=str(no);options[z]=text;no+=1
            links.extend(dict(code=z,idx=i,k=k,arm=r['arm'],label=r['label'],u=r['u'],q=r['q'],cluster=x['cluster'],
                        ended=r['ended'],empty=not text.strip()) for r in g[text])
        inputs.append(dict(no=n,q=x['q'],question=x['question'],given=x['prefixes'][k]['text'],
              witness=x['annotation']['witness'],answers=options))
    assert len(links)==len(records)
    lines(out/'samples.jsonl',inputs)
    lines(out/'key.jsonl',links)
    info=dict(stage=stage,bank=bank,contexts=len(inputs),total=len(records),different=no,sha=sha(out/'samples.jsonl'))
    write(out/'info.json',info);print(info)
