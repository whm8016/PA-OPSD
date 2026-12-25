"""Screen a real complete opening. A pass permits a bounded experiment only."""
from .common import *
from collections import Counter
def run(out,facts):
    r=read(use(facts,'info.json'))
    verify=read(use(r['source'],'verified.json'))
    dataset=read(use(verify['panel'],'info.json'))
    assert verify['scope']=='opening' and verify['mode']=='full' and verify['n']==96
    assert dataset['length']==224
    data=rows(use(facts,'samples.jsonl'))
    assert len(data)==96 and set(x['k'] for x in data)=={'empty'}
    a=read(use(facts,'counts.json'))['empty']
    totals=a['totals']
    assert all(z['n']==32 for z in totals.values())
    checks={k:{m:totals['M'][m]-totals[k][m] for m in ('ok','error','answer','capped','finished','uncertain')} for k in 'PN'}
    for k in checks:
        z=a['comparisons']['M-'+k]
        assert all(v==z['gain'][m]-z['loss'][m] for m,v in checks[k].items())
    allow=all(c['ok']>0 and c['error']<=0 for c in checks.values())
    report=dict(facts=facts,panel=verify['panel'],teacher=verify['teacher_mode'],result=totals,checks=checks,
           eligible=allow,api=0,steps=0,plan=sha(ROOT/'核查完整起草.md'))
    lines(out/'samples.jsonl',data);write(out/'gate.json',report)
    print(report)
