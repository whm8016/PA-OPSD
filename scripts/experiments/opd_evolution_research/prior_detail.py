"""Counterfactual support at the original cut versus empty with the same continuation pair."""
from collections import defaultdict,Counter
from .common import *
from .score import paired,category
import math
PLAN='动笔处补充.md'
def summarize(seq):
    d={'n':len(seq),'literal_yes':sum(s['prefix_agrees'][0] for s in seq),'literal_no':sum(s['prefix_agrees'][1] for s in seq)}
    if not seq:return d
    for arm in 'PNMS':
        s=[t['table'][arm+'_at'] for t in seq]
        d[arm]=dict(right=sum(v['right'] for v in s),positive_first=sum(v['first']>0 for v in s),
          first_to_end=Counter(category(v['first'],v['margin']) for v in s))
    for a,b in [('M_at','N_at'),('M_at','P_at'),('S_at','M_at'),('M_at','M_empty'),('P_at','P_empty'),('S_at','P_at')]:
        ds=[];ks=('margin','prob','valid','invalid','right','first')
        for t in seq:
            x,y=t['table'][a],t['table'][b]
            ds.append(dict(q=t['q'],cluster=t['cluster'],**{k:x[k]-y[k] for k in ks},flip=category(y['margin'],x['margin'])))
        d[a+'-'+b]=paired(ds,ks)|dict(flip=Counter(t['flip'] for t in ds),
             both_up=sum(t['valid']>0 and t['invalid']>0 for t in ds),
             opposite=sum(t['valid']>0 and t['invalid']<0 for t in ds))
    return d
def run(out,report):
    h=read(use(report,'info.json'));ref=read(use(report,'report.json'))
    stage=read(use(h['source'],'verified.json'))
    meta=rows(use(stage['origin'],'samples.jsonl'))
    table=defaultdict(dict)
    for t in rows(use(report,'samples.jsonl')):
        assert t['q'] in {z['q'] for z in meta}
        assert t['arm']+'_'+t['k'] not in table[t['q']]
        table[t['q']][t['arm']+'_'+t['k']]=t
    seq=[]
    for z in meta:
        q=z['q'];t=table[q]
        assert len(t)==8 and {x['idx'] for x in t.values()}=={z['idx']}
        assert z['before']+z['back']==z['original'].split(z['anchor'])[0]
        assert not (z['prefix_agrees'][0] and z['prefix_agrees'][1])
        for x in t.values():
            assert math.isclose(x['prob'],math.exp(x['valid'])/(math.exp(x['invalid'])+math.exp(x['valid'])),abs_tol=1e-8)
        seq.append(dict(**z,nonempty=bool(z['offset']),held_out=q in ('202','1835','2189'),
             literal=any(z['prefix_agrees']),table=t))
    assert len(seq)==28 and sum(t['nonempty'] for t in seq)==25
    split={'all':seq,'nonempty':[t for t in seq if t['nonempty']],'empty':[t for t in seq if not t['nonempty']],
       'literal':[t for t in seq if t['literal']],'other':[t for t in seq if not t['literal']],
       'clear':[t for t in seq if not t['held_out']],'clear_nonempty':[t for t in seq if not t['held_out'] and t['nonempty']]}
    summaries={}
    for name,items in split.items():
        summaries[name]={}
        for layer in ('all','e','p'):
            z=summarize([x for x in items if layer=='all' or x['layer']==layer])
            summaries[name][layer]=z
            if name=='all':
                for a in 'PNMS':assert z[a]['right']==ref[layer][a+'_at']['right']
                for b in ['M_at-N_at','M_at-P_at','S_at-M_at']:
                    assert z[b]['flip']==ref[layer][b]['flip']
                    assert math.isclose(z[b]['mean']['prob'],ref[layer][b]['mean']['prob'],abs_tol=1e-9)
            if z['n']:print(name,layer,z['n'],[z[a]['right'] for a in 'PNMS'],z['M_at-N_at']['flip'])
    write(out/'details.json',summaries);lines(out/'samples.jsonl',seq)
    write(out/'info.json',dict(stage=report,plan=sha(ROOT/PLAN),n=len(seq),api=0,steps=0))
