"""Offline four-way Diagnosis only. Neither predictions nor completion sets use the held-out labels."""
from collections import Counter
import numpy as np
from .clock_score import table,LABELS
from .io import read,write,rows,use,sha,lines
from . import SEED,ROOT

def summary(g,mode):
    a=[x[mode] for x in g]
    assert all(x['answer']==x['early']['answer']==x['recent']['answer'] for x in a)
    assert all(x['total']==sum(x['mass'].values()) and x['mass'][x['answer']]>0 for x in a)
    assert all(0<=max(x['recent']['cost'],x['early']['cost'])<=x['variable']<=x['allbits'] for x in a)
    assert all(set(x['mass']).issubset(LABELS) and set(x['mass'])==set(x['witness']) for x in a)
    totals={k:sum(x[k] for x in a) for k in ['allbits','variable','states','ambiguous']}
    totals.update(n=len(a),classes=Counter(len(x['mass']) for x in a),
        losses=sum(x['vote']!=x['answer'] for x in a),
        fixed_features=sum(x['states']==1 for x in a),
        changing={k:sum(x['unc'][k]>1 for x in a) for k in ['hits','last','run']},
        correct_min=sum(z['gold']==x['answer'] and not x['ambiguous'] for z,x in zip(g,a)),
        correct_max=sum(z['gold'] in x['mass'] for z,x in zip(g,a)),
        same_time=sum(bool(z['ties']) for z in g),time_and_ambiguous=sum(z['ties']>0 and z[mode]['ambiguous'] for z in g),
        variable_people=sum(x['variable']>0 for x in a),order_change=Counter(np.sign(x['recent']['cost']-x['early']['cost']).item() for x in a))
    for k in ('recent','early'):
        v=[x[k]['cost'] for x in a]
        totals[k]=dict(sum=sum(v),cost_per_user=float(np.mean(v)),max=max(v),positive=sum(bool(x) for x in v),
               quantiles=np.quantile(v,[.5,.9,.95]).tolist(),opened=sum(len(x[k]['opened']) for x in a))
    return totals

def run(out,folder):
    check=read(use(folder,'checks.json'));assert check['mode']=='full' and check['n']==700
    examples=rows(use(folder,'predictions.jsonl'));ref=rows(use('diagnosis01','samples.jsonl'))
    for i,(x,r) in enumerate(zip(examples,ref,strict=True)):
        assert x['id']==r['id'] and x['index']==i and x['q']==r['q']
        x['gold']=r['gold']
        x['pred']={}
        for mode in ('O','E'):
            assert x[mode]['answer']==r['pred'][mode]
            x['pred'][mode]=x[mode]['answer']
            x['pred'][mode+'_vote']=x[mode]['vote']
    lines(out/'samples.jsonl',examples)
    for lab,g in [('oof',examples[:420]),('stage',examples[420:560]),('dev',examples[560:]),('joint',examples[420:])]:
        stats=table(g,list(g[0]['pred']),[('O','O_vote'),('E','E_vote'),('O','E'),('O_vote','E_vote')])
        for mode in ['O','E']:
            a=summary(g,mode)
            assert a['correct_min']<=stats['scores'][mode]['correct']<=a['correct_max']
            stats[mode]=a
            print(lab,mode,len(g),a['ambiguous'],a['fixed_features'],a['changing'],a['recent']['sum'],a['allbits'],a['losses'])
        write(out/(lab+'.json'),stats)
    write(out/'checks.json',dict(seed=SEED,bootstrap=10000,api=0,forecast=check['sha'],
          label=sha(use('diagnosis01','samples.jsonl')),plan=sha(ROOT/'诊断可恢复性约定.md')))
