"""Recompute AUC for one learner and for pairs sharing a clock. No refit."""
import math
from collections import defaultdict
from itertools import product
from .io import rows,read,lines,write,sha,use
from . import ROOT

def run(out):
    src=ROOT.parent/'math_teacher_20261218_r1'/'feature_full01'
    assert sha(src/'predictions.jsonl')==read(src/'status.json')['files']['predictions.jsonl']
    events=rows(use('inventory01','events.jsonl'))
    labels=rows(use('inventory01','labels.jsonl'))
    ix={e['prior_index']:e for e in events if e['prior_index'] is not None}
    pred=rows(src/'predictions.jsonl')
    data=[]
    for r in pred:
        e=ix[r['index']]
        assert (r['student'],r['q'],r['y'])==(e['u'],e['q'],labels[e['i']]['y'])
        data.append(dict(u=e['u'],q=e['q'],t=e['t'],i=e['i'],key=r['key'],p=r['p']['window'],y=r['y']))
    assert len(data)==len({r['i'] for r in data})==8851
    lines(out/'samples.jsonl',data)
    groups=defaultdict(list)
    for k in ('u','q','clock','clock_model'):
        pools=defaultdict(lambda:[[],[]])
        for r in data:
            gid=(r[k],) if k in ('u','q') else (r['u'],r['t'],r['key'] if k=='clock_model' else None)
            pools[gid][r['y']].append(r)
        by=defaultdict(list)
        for g,(neg,pos) in pools.items():
            for a,b in product(pos,neg):
                by[g[0]].append(float(a['p']>b['p'])+.5*int(a['p']==b['p']))
        for j,v in by.items():groups[k].append(dict(id=j,n=len(v),auc=sum(v)/len(v)))
    write(out/'groups.json',groups)
    stats={k:dict(n=len(values),pairs=sum(z['n'] for z in values),auc=sum(z['auc'] for z in values)/len(values))
           for k,values in groups.items()}
    assert abs(stats['u']['auc']-.4981)<.00005 and abs(stats['q']['auc']-.7068)<.00005
    case=[r for r in data if r['u']==270 and r['t']=='2021-05-20T14:45:48']
    assert [r['q'] for r in case]==['2293','2289','2295'] and [r['y'] for r in case]==[0,1,1]
    earlier=[e for e in events if e['u']==270 and e['t']<case[0]['t'] and e['q']!='2293']
    assert len(earlier)==190
    for r in case:r['nll']=-math.log(r['p'] if r['y'] else 1-r['p'])
    write(out/'example.json',dict(case=case,n=len(earlier),raw=sha(src/'predictions.jsonl')))
    write(out/'summary.json',stats)
    print(stats,case[0])
