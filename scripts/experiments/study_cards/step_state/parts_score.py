"""Local Diagnosis only, no LLM or API."""
from collections import Counter
import numpy as np
from .clock_score import table
from .io import read,rows,lines,write,use,sha
from . import SEED

def run(out,folder):
    a=rows(use(folder,'predictions.jsonl'))
    b=rows(use('diagnosis01','samples.jsonl'))
    assert len(a)==len(b)==700
    for r,y in zip(a,b):
        assert r['id']==y['id']
        r['gold']=y['gold']
    lines(out/'samples.jsonl',a)
    names=list(a[0]['pred'])
    vs=[(x,'000') for x in names if x!='000']+[('111',x) for x in names if x not in ('000','111')]+[('all1','all0')]
    for k,L in [('oof',a[:420]),('stage',a[420:560]),('dev',a[560:])]:
        sc=table(L,names,vs)
        more={}
        for z,keep in [('same',lambda x:x['exact']),('hit',lambda x:x['hit']),('allwrong',lambda x:x['n'] and not x['hit']),
            ('exact_hit',lambda x:x['exact_hit']),('gap4',lambda x:x['prior_gap']>4 and x['gap']==0),('prior_missing',lambda x:x['prior_gap']<0)]:
            s=[r for r in L if keep(r['simultaneous'])]
            more[z]=dict(n=len(s),correct={name:sum(e['gold']==e['pred'][name] for e in s) for name in names},
                   changed=sum(e['pred']['111']!=e['pred']['000'] for e in s))
        sc['conditions']=more
        write(out/(k+'.json'),sc)
        print(k,{name:(d['correct'],sc['pairs'].get('111-'+name,{}).get('changes')) for name,d in sc['scores'].items()},more['same']['n'])
    write(out/'checks.json',dict(seed=SEED,reps=10000,api=0,pred=sha(use(folder,'predictions.jsonl')),gold=sha(use('diagnosis01','samples.jsonl'))))
